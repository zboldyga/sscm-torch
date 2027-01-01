"""Comprehensive `unittest` + `pytest` suite for `sscm_torch` (`SSCMDataset` & `SSCMDataLoader`).

Designed so that:
- All core NumPy / `EmuBackend` / RNG / `block` vs `global` entropy / `AnnData` / backed `.zarr`, `.h5ad`,
  `.sscm` (`open_mmap` `c_heap_bytes == 0`) / multi-shard `["a.zarr", "b.h5ad"]` / multi-rank DDP tests run
  in `Env A` (`.venv-sscm`, Python 3.13, without PyTorch) via `pytest`.
- The full suite PLUS real PyTorch `2.x` tests (`isinstance(loader, torch.utils.data.DataLoader)`,
  `num_workers=2` under `spawn`, `persistent_workers=True`, `pin_memory=True`, `sparse_csr_tensor` worker
  safety, `residence="stream"` worker compressed-packet gather, `DistributedSampler`, custom `batch_sampler`,
  and `collate_fn`) run in `Env B` (`py-torch`, Python 3.11 + `torch`) via `python -m unittest` or `pytest`.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import pickle
import tempfile
import unittest

import numpy as np
import scipy.sparse as sp

_LOCAL_EMU_H = Path(__file__).resolve().parent / "emu.h"
if _LOCAL_EMU_H.is_file():
    os.environ.setdefault("SSCM_EMU_H", str(_LOCAL_EMU_H))

import sscm
import sscm_torch
from sscm.cuda import DeviceSSCMMatrix
from sscm_torch import (
    SSCMDataLoader,
    SSCMDataset,
    TokenBatch,
    sscm_collate,
)
from sscm_torch._shuffler import _build_epoch_row_order, _make_epoch_rng
from sscm_torch._tensor import (
    _PipeTensorBox,
    _cpu_pack_tokens,
    _has_torch,
    _share_store_torch_memory,
    _torch_shm_available,
)

HAS_TORCH = _has_torch()
if HAS_TORCH:
    import torch
    from torch.utils.data import BatchSampler, DataLoader, Dataset, DistributedSampler, SubsetRandomSampler


def _make_counts_and_norm(
    n_rows: int = 240,
    n_cols: int = 64,
    *,
    density: float = 0.22,
    seed: int = 42,
) -> tuple[sscm.SSCMMatrix, sscm.SSCMMatrix]:
    rng = np.random.default_rng(seed)
    csr = sp.random(
        n_rows,
        n_cols,
        density=density,
        format="csr",
        random_state=rng,
        data_rvs=lambda n: rng.integers(1, 18, size=n, dtype=np.int32),
    )
    csr.sort_indices()
    csr_arr = csr.toarray()
    csr_arr[5, :] = 0  # explicit all-zero cell
    raw = sscm.SSCMMatrix(sp.csr_matrix(csr_arr))
    rs = np.asarray(raw.sum(axis=1)).ravel().astype(np.float64)
    sf = np.where(rs > 0, 1e4 / np.maximum(rs, 1.0), 1.0)
    norm = np.log1p(raw.astype(np.float32) * sf[:, None]).astype(np.float32)
    return raw, norm


def _sum_collate(samples):
    xs = torch.stack([s[0] for s in samples], dim=0)
    ids_t = torch.stack([s[1]["id"] for s in samples], dim=0)
    return xs.sum(dim=1), ids_t


def _to_np(x):
    if HAS_TORCH and isinstance(x, torch.Tensor):
        if x.layout == torch.sparse_csr:
            ip = x.crow_indices().detach().cpu().numpy()
            ix = x.col_indices().detach().cpu().numpy()
            iv = x.values().detach().cpu().numpy()
            return sp.csr_matrix((iv, ix, ip), shape=tuple(x.shape)).toarray()
        return x.detach().cpu().numpy()
    return np.asarray(x)


class TestRNGAndShufflingStatisticalProperties(unittest.TestCase):
    """Verify collision-free `SeedSequence([seed, epoch])` seeding, `.set_epoch()`, and `block` vs `global` mixing."""

    def test_seed_epoch_no_additive_collision_and_negative_seeds(self) -> None:
        for priv in (
            "_build_epoch_row_order",
            "_make_epoch_rng",
            "_has_torch",
            "_PipeTensorBox",
            "_torch_shm_available",
            "_share_store_torch_memory",
            "_cpu_pack_tokens",
        ):
            self.assertFalse(hasattr(sscm_torch, priv), f"Private helper {priv} leaked onto sscm_torch")
        self.assertTrue(callable(_build_epoch_row_order) and callable(_make_epoch_rng))
        self.assertTrue(callable(_cpu_pack_tokens) and callable(_share_store_torch_memory) and _PipeTensorBox is not None)

        _, norm = _make_counts_and_norm(128, 24, seed=10)
        ids = np.arange(128, dtype=np.int64)

        for shuf_mode in ("global", "block"):
            ldr_0 = SSCMDataLoader(
                dataset=norm,
                batch_size=32,
                shuffle=True,
                shuffle_mode=shuf_mode,
                block_rows=16,
                shuffle_buffer_rows=64,
                seed=0,
                obs_tensors={"id": ids},
                as_torch=False,
            )
            ldr_0.set_epoch(1)
            order_s0_e1 = np.concatenate([ob["id"] for _, ob in ldr_0])

            ldr_1 = SSCMDataLoader(
                norm,
                batch_size=32,
                shuffle=True,
                shuffle_mode=shuf_mode,
                block_rows=16,
                shuffle_buffer_rows=64,
                seed=1,
                obs_tensors={"id": ids},
                as_torch=False,
            )
            ldr_1.set_epoch(0)
            order_s1_e0 = np.concatenate([ob["id"] for _, ob in ldr_1])

            self.assertFalse(
                np.array_equal(order_s0_e1, order_s1_e0),
                f"(seed=0, epoch=1) collided with (seed=1, epoch=0) under shuffle_mode={shuf_mode!r}",
            )
            self.assertEqual(sorted(order_s0_e1.tolist()), list(range(128)))
            self.assertEqual(sorted(order_s1_e0.tolist()), list(range(128)))

            # Replay determinism via `set_epoch(1)` + auto-increment across epochs
            ldr_0.set_epoch(1)
            replay_s0_e1 = np.concatenate([ob["id"] for _, ob in ldr_0])
            np.testing.assert_array_equal(replay_s0_e1, order_s0_e1)
            next_auto_e2 = np.concatenate([ob["id"] for _, ob in ldr_0])
            self.assertFalse(np.array_equal(next_auto_e2, order_s0_e1))

            # Negative seeds work cleanly without SeedSequence ValueError
            ldr_neg = SSCMDataLoader(
                norm,
                batch_size=32,
                shuffle=True,
                shuffle_mode=shuf_mode,
                seed=-42,
                obs_tensors={"id": ids},
                as_torch=False,
            )
            neg_ids = np.concatenate([ob["id"] for _, ob in ldr_neg])
            self.assertEqual(sorted(neg_ids.tolist()), list(range(128)))

    def test_block_and_global_entropy_on_sorted_studies(self) -> None:
        n_obs = 4096
        n_studies = 8
        study_labels = np.repeat(np.arange(n_studies, dtype=np.int64), n_obs // n_studies)
        counts = sp.csr_matrix((n_obs, 16), dtype=np.int32)
        mat = sscm.SSCMMatrix(counts, dtype=np.float32)
        max_h = math.log2(n_studies)  # 3.0 bits

        for shuf_mode in ("global", "block"):
            ldr = SSCMDataLoader(
                mat,
                batch_size=256,
                shuffle=True,
                shuffle_mode=shuf_mode,
                block_rows=128,
                shuffle_buffer_rows=2048,
                seed=123,
                obs_tensors={"study": study_labels, "row_id": np.arange(n_obs, dtype=np.int64)},
                as_torch=False,
            )
            seen_rows: list[int] = []
            batch_entropies: list[float] = []
            for _, ob in ldr:
                seen_rows.extend(int(r) for r in ob["row_id"])
                cnt = np.bincount(ob["study"], minlength=n_studies).astype(np.float64)
                p = cnt / cnt.sum()
                p_nz = p[p > 0]
                batch_entropies.append(float(-np.sum(p_nz * np.log2(p_nz))))

            self.assertEqual(len(seen_rows), n_obs)
            self.assertEqual(sorted(seen_rows), list(range(n_obs)))
            mean_h = float(np.mean(batch_entropies))
            self.assertGreater(mean_h, 0.95 * max_h, f"Low study entropy {mean_h:.4f} for {shuf_mode}")


class TestBackedAndMultiShardInputs(unittest.TestCase):
    """Verify `.zarr`, `.h5ad` (`sscm_matrix` & `csr_matrix`), `.sscm` (`open_mmap`), `AnnData`, and multi-shard lists."""

    def test_anndata_backed_mmap_and_multishard_parity(self) -> None:
        import anndata as ad
        import pandas as pd

        raw_a, _ = _make_counts_and_norm(130, 40, seed=1)
        raw_b, _ = _make_counts_and_norm(110, 40, seed=2)
        raw_c, _ = _make_counts_and_norm(90, 40, seed=3)

        obs_a = pd.DataFrame(
            {
                "cell_type": pd.Categorical(["T" if i % 2 == 0 else "B" for i in range(130)]),
                "score": np.linspace(0.0, 1.0, 130, dtype=np.float32),
            },
            index=[f"a_{i}" for i in range(130)],
        )
        obs_b = pd.DataFrame(
            {
                "cell_type": pd.Categorical(["NK" if i % 3 == 0 else "T" for i in range(110)]),
                "score": np.linspace(1.0, 2.0, 110, dtype=np.float32),
            },
            index=[f"b_{i}" for i in range(110)],
        )

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td_str:
            td = Path(td_str)
            p_zarr_a = td / "shard_a.zarr"
            p_h5_b = td / "shard_b.h5ad"
            p_h5_csr = td / "csr_only.h5ad"
            p_sscm_c = td / "shard_c.sscm"

            ad_a = ad.AnnData(X=raw_a, obs=obs_a, layers={"alt": raw_a * 2})
            ad_b = ad.AnnData(X=raw_b.tocsr(), obs=obs_b, layers={"alt": (raw_b * 2).tocsr()})
            sscm.write(p_zarr_a, ad_a)
            sscm.write(p_h5_b, ad_b)
            ad_b.write_h5ad(p_h5_csr)  # raw csr_matrix encoding on disk
            sscm.write(p_sscm_c, raw_c)

            # 1. Local `.sscm` path uses zero-copy `open_mmap()` (`c_heap_bytes == 0`) & pickles compactly!
            ldr_sscm = SSCMDataLoader(p_sscm_c, batch_size=32, shuffle=True, as_torch=False)
            self.assertEqual(ldr_sscm.effective_shuffle_mode, "global")
            self.assertIsNotNone(ldr_sscm.cpu_matrix)
            assert ldr_sscm.cpu_matrix is not None
            self.assertEqual(ldr_sscm.cpu_matrix.store.c_heap_bytes, 0)
            self.assertLess(len(pickle.dumps(ldr_sscm.cpu_matrix)), 1024)
            ldr_sscm.cpu_matrix.store.close()

            # 2. Backed `.zarr` and `csr_matrix` `.h5ad` default automatically to `shuffle_mode="block"`!
            for p_disk, exp_mat in [(p_zarr_a, raw_a.toarray()), (p_h5_csr, raw_b.toarray())]:
                row_ids = np.arange(exp_mat.shape[0], dtype=np.int64)
                ldr_b = SSCMDataLoader(
                    p_disk,
                    batch_size=29,
                    shuffle=True,
                    block_rows=32,
                    shuffle_buffer_rows=64,
                    obs_tensors={"rid": row_ids},
                    dtype=np.float32,
                    as_torch=False,
                )
                self.assertEqual(ldr_b.effective_shuffle_mode, "block")
                seen = []
                for xb, ob in ldr_b:
                    rids = ob["rid"]
                    np.testing.assert_allclose(xb, exp_mat[rids].astype(np.float32), rtol=1e-6, atol=0.0)
                    seen.extend(int(i) for i in rids)
                self.assertEqual(sorted(seen), list(range(exp_mat.shape[0])))

            # 3. Backed `.zarr` with `residence="stream", backend="emu"` out-of-core GPU warp decode!
            ldr_b_stream = SSCMDataLoader(
                p_zarr_a,
                batch_size=32,
                shuffle=True,
                block_rows=32,
                shuffle_buffer_rows=64,
                residence="stream",
                backend="emu",
                obs_tensors={"rid": np.arange(130, dtype=np.int64)},
                dtype=np.float32,
                as_torch=False,
            )
            seen_bs = []
            ref_a = raw_a.toarray().astype(np.float32)
            for xb, ob in ldr_b_stream:
                rids = ob["rid"]
                np.testing.assert_allclose(xb, ref_a[rids], rtol=1e-6, atol=0.0)
                seen_bs.extend(int(i) for i in rids)
            self.assertEqual(sorted(seen_bs), list(range(130)))
            self.assertGreater(ldr_b_stream.last_epoch_stats.h2d_payload_bytes, 0)

            # 4. Chained 2D sliced `BackedAnnData` view + `layer="alt"` + `obs_keys`!
            b_view = sscm.read(p_zarr_a, backed=True)[10:100:2, [3, 9, 15, 27]]
            ldr_view = SSCMDataLoader(
                b_view,
                batch_size=16,
                shuffle=False,
                layer="alt",
                obs_keys=["cell_type", "score"],
                dtype=np.float32,
                as_torch=False,
            )
            xs_v, scores_v = [], []
            for xb, ob in ldr_view:
                xs_v.append(xb)
                scores_v.append(ob["score"])
            exp_view = (raw_a.toarray()[10:100:2][:, [3, 9, 15, 27]] * 2).astype(np.float32)
            np.testing.assert_allclose(np.vstack(xs_v), exp_view, rtol=1e-6, atol=0.0)
            np.testing.assert_allclose(np.concatenate(scores_v), obs_a["score"].to_numpy()[10:100:2])

            # 5. Virtual multi-file corpus `["shard_a.zarr", "shard_b.h5ad"]` with unified categorical `obs_keys`!
            total_n = 130 + 110
            global_ids = np.arange(total_n, dtype=np.int64)
            ref_ab = np.vstack([raw_a.toarray(), raw_b.toarray()]).astype(np.float32)
            hvg_cols = np.array([0, 5, 12, 25, 39], dtype=np.int64)

            for mode in ("dense", "csr", "tokens"):
                ldr_multi = SSCMDataLoader(
                    [p_zarr_a, p_h5_b],
                    batch_size=35,
                    shuffle=True,
                    block_rows=32,
                    shuffle_buffer_rows=96,
                    cols=(hvg_cols if mode != "tokens" else None),
                    mode=mode,  # type: ignore[arg-type]
                    max_tokens=(16 if mode == "tokens" else None),
                    obs_keys=["cell_type", "score"],
                    obs_tensors={"gid": global_ids},
                    dtype=np.float32,
                    as_torch=False,
                )
                self.assertEqual(len(ldr_multi), math.ceil(total_n / 35))
                seen_m = []
                all_ct_codes = np.empty(total_n, dtype=np.int64)
                for xb, ob in ldr_multi:
                    gids = ob["gid"]
                    all_ct_codes[gids] = ob["cell_type"]
                    seen_m.extend(int(i) for i in gids)
                    if mode == "dense":
                        np.testing.assert_allclose(xb, ref_ab[gids][:, hvg_cols], rtol=1e-6, atol=0.0)
                    elif mode == "csr":
                        ip, ix, iv = xb
                        got_c = sp.csr_matrix((iv, ix, ip), shape=(len(gids), len(hvg_cols))).toarray()
                        np.testing.assert_allclose(got_c, ref_ab[gids][:, hvg_cols], rtol=1e-6, atol=0.0)
                    else:
                        self.assertIsInstance(xb, TokenBatch)
                        self.assertEqual(xb.col_ids.shape, (len(gids), 16))

                self.assertEqual(sorted(seen_m), list(range(total_n)))
                # Verify "T" cells in shard A (`a_0`) and shard B (`b_1`) received the EXACT SAME category code!
                self.assertEqual(int(all_ct_codes[0]), int(all_ct_codes[130 + 1]))
                self.assertEqual(len(np.unique(all_ct_codes)), 3)  # {"B", "NK", "T"}


class TestMultiRankDDPPartitioning(unittest.TestCase):
    """Verify deterministic multi-rank DDP partitioning across `world_size` ranks (`all_reduce` safe!)."""

    def test_ddp_ranks_equal_batches_and_disjoint_coverage(self) -> None:
        _, norm = _make_counts_and_norm(150, 24, seed=77)
        ref = norm.toarray()
        ids = np.arange(150, dtype=np.int64)
        world_size = 4

        for shuf, smode in [(False, "global"), (True, "global"), (True, "block")]:
            for drop_last in (False, True):
                rank_lengths: list[int] = []
                rank_seen: list[list[int]] = []
                for rk in range(world_size):
                    ldr = SSCMDataLoader(
                        norm,
                        batch_size=16,
                        shuffle=shuf,
                        shuffle_mode=smode,  # type: ignore[arg-type]
                        block_rows=20,
                        shuffle_buffer_rows=64,
                        drop_last=drop_last,
                        seed=555,
                        rank=rk,
                        world_size=world_size,
                        obs_tensors={"id": ids},
                        as_torch=False,
                    )
                    ldr.set_epoch(3)
                    r_ids: list[int] = []
                    n_b = 0
                    for xb, ob in ldr:
                        cids = ob["id"]
                        np.testing.assert_allclose(xb, ref[cids], rtol=1e-5, atol=1e-6)
                        r_ids.extend(int(i) for i in cids)
                        n_b += 1
                    self.assertEqual(n_b, len(ldr))
                    rank_lengths.append(n_b)
                    rank_seen.append(r_ids)

                # Every DDP rank MUST execute the exact same number of batches (`all_reduce` safety)!
                self.assertEqual(len(set(rank_lengths)), 1, f"Unequal batch counts across ranks: {rank_lengths}")
                flat_seen = [i for sub in rank_seen for i in sub]
                if drop_last:
                    # Strictly disjoint across all ranks
                    self.assertEqual(len(flat_seen), len(set(flat_seen)))
                    self.assertEqual(len(flat_seen), (150 // (world_size * 16)) * (world_size * 16))
                else:
                    # Full coverage of all 150 cells with <= world_size - 1 wrap padding
                    self.assertEqual(set(flat_seen), set(range(150)))
                    self.assertEqual(len(flat_seen), math.ceil(150 / world_size) * world_size)


@unittest.skipUnless(HAS_TORCH, "PyTorch-specific subclassing, multiprocessing, and sampler tests require torch")
class TestPyTorchNativeDataLoaderIntegration(unittest.TestCase):
    """Full real-PyTorch tests (`Env B`): `DataLoader` subclassing, `num_workers=2`, `DistributedSampler`, etc."""

    def test_subclassing_and_standard_torch_dataloader_interop(self) -> None:
        _, norm = _make_counts_and_norm(100, 32, seed=19)
        ref = norm.toarray()
        ds = SSCMDataset(data=norm, mode="dense", obs_tensors={"id": np.arange(100, dtype=np.int64)}, as_torch=True)
        self.assertIsInstance(ds, Dataset)

        ldr = SSCMDataLoader(dataset=ds, batch_size=24, shuffle=True, seed=9)
        self.assertIsInstance(ldr, DataLoader)
        self.assertEqual(ldr.batch_size, 24)
        self.assertFalse(ldr.drop_last)

        # Also verify vanilla `torch.utils.data.DataLoader` works directly with `SSCMDataset` + `sscm_collate`
        vanilla_nw = 2 if _torch_shm_available() else 0
        vanilla = DataLoader(ds, batch_size=25, shuffle=False, collate_fn=sscm_collate, num_workers=vanilla_nw)
        got_parts = []
        for xb, ob in vanilla:
            self.assertIsInstance(xb, torch.Tensor)
            self.assertIsInstance(ob["id"], torch.Tensor)
            got_parts.append(xb.numpy())
        np.testing.assert_allclose(np.vstack(got_parts), ref, rtol=1e-5, atol=1e-6)

    def test_num_workers_cpu_and_stream_all_modes_and_persistent_workers(self) -> None:
        _, norm = _make_counts_and_norm(180, 48, seed=29)
        hvg = np.arange(0, 48, 2, dtype=np.int64)
        ref_full = norm.toarray()
        ref_hvg = ref_full[:, hvg]
        ids = np.arange(180, dtype=np.int64)

        for mode in ("dense", "csr", "tokens"):
            cols = hvg if mode != "tokens" else None
            ldr = SSCMDataLoader(
                norm,
                batch_size=32,
                shuffle=True,
                seed=71,
                cols=cols,
                mode=mode,  # type: ignore[arg-type]
                max_tokens=(20 if mode == "tokens" else None),
                obs_tensors={"id": ids},
                num_workers=2,
                persistent_workers=True,
                pin_memory=True,
                as_torch=True,
            )
            self.assertIsInstance(ldr, DataLoader)

            epoch_orders = []
            for ep in range(2):
                ldr.set_epoch(ep)
                seen = []
                for xb, ob in ldr:
                    cids = ob["id"].numpy()
                    seen.extend(cids.tolist())
                    if mode == "dense":
                        self.assertIsInstance(xb, torch.Tensor)
                        np.testing.assert_allclose(_to_np(xb), ref_hvg[cids], rtol=1e-5, atol=1e-6)
                    elif mode == "csr":
                        self.assertIsInstance(xb, torch.Tensor)
                        self.assertEqual(xb.layout, torch.sparse_csr)
                        np.testing.assert_allclose(_to_np(xb), ref_hvg[cids], rtol=1e-5, atol=1e-6)
                    else:
                        self.assertIsInstance(xb, TokenBatch)
                        self.assertIsInstance(xb.col_ids, torch.Tensor)
                        self.assertEqual(xb.col_ids.shape, (len(cids), 20))
                self.assertEqual(sorted(seen), list(range(180)))
                self.assertEqual(
                    getattr(ldr.last_epoch_stats, "rows", getattr(ldr.last_epoch_stats, "cells", None)), 180
                )
                epoch_orders.append(seen)

            self.assertNotEqual(epoch_orders[0], epoch_orders[1])

        # `num_workers=2` with `residence="stream"` (`backend="emu"`): workers pack compact compressed packets!
        for mode in ("dense", "csr", "tokens"):
            ldr_st = SSCMDataLoader(
                norm,
                batch_size=40,
                shuffle=True,
                seed=88,
                cols=(hvg if mode != "tokens" else None),
                mode=mode,  # type: ignore[arg-type]
                max_tokens=(20 if mode == "tokens" else None),
                obs_tensors={"id": ids},
                residence="stream",
                backend="emu",
                num_workers=2,
                as_torch=True,
            )
            seen_st = []
            for xb, ob in ldr_st:
                cids = ob["id"].numpy()
                seen_st.extend(cids.tolist())
                if mode in ("dense", "csr"):
                    np.testing.assert_allclose(_to_np(xb), ref_hvg[cids], rtol=1e-5, atol=1e-6)
                else:
                    self.assertIsInstance(xb, TokenBatch)
                    self.assertEqual(xb.col_ids.shape, (len(cids), 20))
            self.assertEqual(sorted(seen_st), list(range(180)))
            self.assertGreater(ldr_st.last_epoch_stats.h2d_payload_bytes, 0)

    def test_num_workers_on_backed_zarr_sscm_and_multishard(self) -> None:
        import anndata as ad

        raw_a, _ = _make_counts_and_norm(140, 32, seed=401)
        raw_b, _ = _make_counts_and_norm(120, 32, seed=402)
        ref = np.vstack([raw_a.toarray(), raw_b.toarray()]).astype(np.float32)

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td_s:
            td = Path(td_s)
            pz = td / "a.zarr"
            ps = td / "b.sscm"
            sscm.write(pz, ad.AnnData(X=raw_a))
            sscm.write(ps, raw_b)

            ldr = SSCMDataLoader(
                [pz, ps],
                batch_size=32,
                shuffle=True,
                block_rows=32,
                shuffle_buffer_rows=96,
                num_workers=2,
                obs_tensors={"gid": np.arange(260, dtype=np.int64)},
                dtype=np.float32,
                as_torch=True,
            )
            self.assertEqual(ldr.effective_shuffle_mode, "block")
            seen = []
            for xb, ob in ldr:
                self.assertIsInstance(xb, torch.Tensor)
                gids = ob["gid"].numpy()
                np.testing.assert_allclose(xb.numpy(), ref[gids], rtol=1e-6, atol=0.0)
                seen.extend(gids.tolist())
            self.assertEqual(sorted(seen), list(range(260)))
            for sh in ldr._sscm_dataset._shards:
                if isinstance(sh, sscm.SSCMMatrix):
                    sh.store.close()

    def test_distributed_sampler_custom_batch_sampler_and_custom_collate(self) -> None:
        _, norm = _make_counts_and_norm(96, 20, seed=55)
        ref = norm.toarray()
        ds = SSCMDataset(norm, obs_tensors={"id": np.arange(96, dtype=np.int64)}, as_torch=True)

        # 1. Explicit `torch.utils.data.DistributedSampler` across 3 ranks (both num_workers=0 and num_workers=2!)
        for nw in (0, 2):
            all_rank_ids = []
            for rk in range(3):
                samp = DistributedSampler(ds, num_replicas=3, rank=rk, shuffle=True, seed=17, drop_last=False)
                ldr = SSCMDataLoader(ds, batch_size=16, sampler=samp, num_workers=nw)
                ldr.set_epoch(2)
                self.assertEqual(ldr.effective_shuffle_mode, "sampler")
                rk_ids = []
                for xb, ob in ldr:
                    cids = ob["id"].numpy()
                    np.testing.assert_allclose(xb.numpy(), ref[cids], rtol=1e-5, atol=1e-6)
                    rk_ids.extend(cids.tolist())
                self.assertEqual(len(rk_ids), 32)
                all_rank_ids.extend(rk_ids)
            self.assertEqual(sorted(all_rank_ids), list(range(96)))

        # 2. Custom `batch_sampler`
        sub_samp = SubsetRandomSampler(list(range(0, 96, 2)))
        b_samp = BatchSampler(sub_samp, batch_size=12, drop_last=False)
        ldr_bs = SSCMDataLoader(ds, batch_sampler=b_samp, num_workers=0)
        seen_even = []
        for xb, ob in ldr_bs:
            seen_even.extend(ob["id"].tolist())
            self.assertEqual(xb.shape[1], 20)
        self.assertEqual(sorted(seen_even), list(range(0, 96, 2)))

        # 3. Custom `collate_fn` (both `num_workers=0` and `num_workers=2`)
        for nw in (0, 2):
            ldr_col = SSCMDataLoader(ds, batch_size=24, shuffle=False, collate_fn=_sum_collate, num_workers=nw)
            row_sums, got_ids = [], []
            for s_vec, id_vec in ldr_col:
                row_sums.append(s_vec.numpy())
                got_ids.append(id_vec.numpy())
            np.testing.assert_allclose(np.concatenate(row_sums), ref.sum(axis=1), rtol=1e-5, atol=1e-5)
            np.testing.assert_array_equal(np.concatenate(got_ids), np.arange(96))

        # 4. DeviceSSCMMatrix (`vram` on EmuBackend) with PyTorch tensor output
        dev_m = DeviceSSCMMatrix(norm, backend="emu")
        ldr_vram = SSCMDataLoader(dev_m, batch_size=32, shuffle=False, residence="vram", backend="emu", as_torch=True)
        vram_parts = [xb.numpy() for xb in ldr_vram]
        np.testing.assert_allclose(np.vstack(vram_parts), ref, rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
