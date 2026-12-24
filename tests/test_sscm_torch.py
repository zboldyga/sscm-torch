"""Unit tests for `sscm_torch` public API hygiene, `SSCMDataset`, `SSCMDataLoader`, `pack_tokens`,
`TokenBatch`, and deterministic epoch shuffling reproducibility.
"""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

import sscm
import sscm_torch
from sscm_torch import EpochLoaderStats, SSCMDataLoader, SSCMDataset, TokenBatch, pack_tokens, sscm_collate


def _has_torch() -> bool:
    try:
        import torch  # noqa: F401

        return True
    except ImportError:
        return False


def test_exports_and_zero_private_sscm_accesses_ast() -> None:
    """Confirm `sscm_torch.__all__` hygiene and zero private `sscm._*` imports or `_*` accesses on `sscm` objects."""
    assert sscm_torch.__all__ == [
        "EpochLoaderStats",
        "SSCMDataLoader",
        "SSCMDataset",
        "TokenBatch",
        "__version__",
        "pack_tokens",
        "sscm_collate",
    ]
    assert TokenBatch is sscm.TokenBatch
    sample_obj = {"a": 1}
    assert sscm_collate(sample_obj) is sample_obj
    allowed_private_submodules = {"_dataset", "_loader", "_shuffler", "_tensor"}
    for name in vars(sscm_torch):
        if name.startswith("_") and not (name.startswith("__") and name.endswith("__")):
            assert name in allowed_private_submodules, f"Unexpected private binding {name!r} on top-level sscm_torch"

    pkg_dir = Path(sscm_torch.__file__).resolve().parent
    internal_receivers = {"self", "clone", "loader", "sscm_ds", "raw_src", "ds"}
    forbidden_sscm_attrs = {
        "_T",
        "_pipe",
        "_multi",
        "_store",
        "_row_idx",
        "_col_idx",
        "_core",
        "_data_buf",
        "_aux_buf",
        "_core_view",
        "_tocsr_raw",
        "_from_parts",
        "_dev_store",
        "_cpu",
        "_cpu_store",
    }

    for py_file in sorted(pkg_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "sscm" or alias.name.startswith("sscm."):
                        assert not any(part.startswith("_") for part in alias.name.split(".")), (
                            f"Forbidden private sscm import {alias.name!r} in {py_file.name}:{node.lineno}"
                        )
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module == "sscm" or node.module.startswith("sscm."):
                    assert not any(part.startswith("_") for part in node.module.split(".")), (
                        f"Forbidden private sscm module import {node.module!r} in {py_file.name}:{node.lineno}"
                    )
                    for alias in node.names:
                        assert not alias.name.startswith("_"), (
                            f"Forbidden private symbol {alias.name!r} imported from {node.module!r} "
                            f"in {py_file.name}:{node.lineno}"
                        )
            elif isinstance(node, ast.Attribute) and node.attr.startswith("_"):
                if node.attr.startswith("__") and node.attr.endswith("__"):
                    continue
                if node.attr == "_fields":
                    continue
                assert node.attr not in forbidden_sscm_attrs, (
                    f"Forbidden sscm private attribute .{node.attr} in {py_file.name}:{node.lineno}"
                )
                # Walk attribute base chain (`self._sscm_dataset._fetch_submatrix` -> `self`)
                base = node.value
                while isinstance(base, ast.Attribute):
                    base = base.value
                assert isinstance(base, ast.Name) and base.id in internal_receivers, (
                    f"Unexpected private attribute access {ast.unparse(node)!r} in {py_file.name}:{node.lineno}"
                )


def test_pack_tokens_and_token_batch_semantics() -> None:
    rng = np.random.default_rng(101)
    counts = np.array(
        [
            [0, 5, 1, 9, 0, 3],
            [0, 0, 0, 0, 0, 0],
            [2, 0, 8, 0, 4, 1],
            [7, 6, 0, 0, 0, 0],
        ],
        dtype=np.int32,
    )
    X = np.log1p(sscm.SSCMMatrix(sp.csr_matrix(counts), dtype=np.float32) * rng.uniform(0.8, 1.3, size=(4, 1)))
    ref_dense = X.toarray()

    tb_np = pack_tokens(X, max_tokens=3, truncate_policy="top_values", as_torch=False)
    assert isinstance(tb_np, TokenBatch)
    col_ids, vals, lens = tb_np
    assert tb_np.col_ids is col_ids and tb_np.values is vals and tb_np.lengths is lens
    assert col_ids.shape == (4, 3) and vals.shape == (4, 3) and lens.shape == (4,)
    assert int(lens[0]) == 3 and int(lens[1]) == 0 and int(lens[2]) == 3 and int(lens[3]) == 2
    assert np.all(col_ids[1] == -1) and np.all(vals[1] == 0.0)
    assert col_ids[3, 2] == -1 and vals[3, 2] == 0.0
    # Top-3 columns of row 0 in descending value order: counts [9, 5, 3] -> cols [3, 1, 5]
    np.testing.assert_array_equal(col_ids[0], [3, 1, 5])
    np.testing.assert_allclose(vals[0], ref_dense[0, [3, 1, 5]], rtol=1e-6)

    tb_first = pack_tokens(X, rows=[2, 0], max_tokens=2, truncate_policy="first", as_torch=False)
    np.testing.assert_array_equal(tb_first.col_ids[0], [0, 2])
    np.testing.assert_array_equal(tb_first.col_ids[1], [1, 2])

    if _has_torch():
        import torch

        tb_t = pack_tokens(X, max_tokens=3, truncate_policy="top_values", as_torch=True)
        assert isinstance(tb_t, TokenBatch)
        assert isinstance(tb_t.col_ids, torch.Tensor)
        assert isinstance(tb_t.values, torch.Tensor)
        assert isinstance(tb_t.lengths, torch.Tensor)
        np.testing.assert_array_equal(tb_t.col_ids.cpu().numpy(), col_ids)
        np.testing.assert_allclose(tb_t.values.cpu().numpy(), vals, rtol=1e-6)
        np.testing.assert_array_equal(tb_t.lengths.cpu().numpy(), lens)


@pytest.mark.parametrize("mode", ["dense", "csr", "tokens"])
def test_dataset_and_dataloader_numpy_and_torch(mode: str) -> None:
    rng = np.random.default_rng(2026)
    n_obs, n_vars = 38, 24
    counts = rng.poisson(1.1, size=(n_obs, n_vars)).astype(np.int32)
    counts[5, :] = 0
    X = np.log1p(sscm.SSCMMatrix(sp.csr_matrix(counts), dtype=np.float32))
    obs_ids = np.arange(n_obs, dtype=np.int64)
    cols = np.array([1, 4, 9, 15, 22], dtype=np.int64) if mode != "tokens" else None
    max_tok = 8 if mode == "tokens" else None
    ref_dense = (X if cols is None else X[:, cols]).toarray()

    as_torch_modes = [False, True] if _has_torch() else [False]
    for as_torch in as_torch_modes:
        ds = SSCMDataset(
            X,
            cols=cols,
            mode=mode,  # type: ignore[arg-type]
            max_tokens=max_tok,
            obs_tensors={"cid": obs_ids},
            as_torch=as_torch,
        )
        assert len(ds) == n_obs
        assert ds.shape == (n_obs, len(cols) if cols is not None else n_vars)

        # Single item & batch `__getitems__`
        item0_x, item0_obs = ds[0]
        assert int(item0_obs["cid"]) == 0
        bx, bobs = ds.__getitems__([5, 0, 17])
        got_cids = bobs["cid"].cpu().numpy() if as_torch else bobs["cid"]
        np.testing.assert_array_equal(got_cids, [5, 0, 17])
        if mode == "dense":
            arr_b = bx.cpu().numpy() if as_torch else bx
            np.testing.assert_allclose(arr_b, ref_dense[[5, 0, 17]], rtol=1e-5, atol=1e-6)
        elif mode == "tokens":
            assert isinstance(item0_x, TokenBatch) and isinstance(bx, TokenBatch)

        loader = SSCMDataLoader(
            dataset=ds,
            batch_size=9,
            shuffle=True,
            seed=42,
            residence="cpu",
            as_torch=as_torch,
        )
        seen: list[int] = []
        for batch_x, batch_obs in loader:
            cids = (batch_obs["cid"].cpu().numpy() if as_torch else batch_obs["cid"]).astype(np.int64)
            seen.extend(cids.tolist())
            bsz = len(cids)
            if mode == "dense":
                if as_torch:
                    import torch

                    assert isinstance(batch_x, torch.Tensor)
                    arr = batch_x.cpu().numpy()
                else:
                    arr = np.asarray(batch_x)
                np.testing.assert_allclose(arr, ref_dense[cids], rtol=1e-5, atol=1e-6)
            elif mode == "csr":
                if as_torch:
                    import torch

                    assert isinstance(batch_x, torch.Tensor) and batch_x.layout == torch.sparse_csr
                    arr = batch_x.to_dense().cpu().numpy()
                else:
                    ip, ix, iv = batch_x
                    arr = sp.csr_matrix((iv, ix, ip), shape=(bsz, ref_dense.shape[1])).toarray()
                np.testing.assert_allclose(arr, ref_dense[cids], rtol=1e-5, atol=1e-6)
            else:
                assert isinstance(batch_x, TokenBatch)
                t_ids = batch_x.col_ids.cpu().numpy() if as_torch else batch_x.col_ids
                t_vals = batch_x.values.cpu().numpy() if as_torch else batch_x.values
                t_lens = batch_x.lengths.cpu().numpy() if as_torch else batch_x.lengths
                assert t_ids.shape == (bsz, 8)
                for i_r, cid in enumerate(cids):
                    ln = int(t_lens[i_r])
                    nz = int(np.count_nonzero(ref_dense[cid]))
                    assert ln == min(nz, 8)
                    if ln < 8:
                        assert np.all(t_ids[i_r, ln:] == -1)
                        assert np.all(t_vals[i_r, ln:] == 0.0)

        assert sorted(seen) == list(range(n_obs))
        assert isinstance(loader.last_epoch_stats, EpochLoaderStats)
        assert loader.last_epoch_stats.cells == n_obs


@pytest.mark.parametrize("shuffle_mode", ["global", "block"])
def test_epoch_shuffling_reproducibility_and_set_epoch(shuffle_mode: str) -> None:
    """Verify deterministic `[seed, epoch]` epoch permutations across loaders and `.set_epoch(k)`."""
    rng = np.random.default_rng(77)
    n_obs, n_vars = 64, 16
    X = sscm.SSCMMatrix(sp.csr_matrix(rng.poisson(1.2, size=(n_obs, n_vars)).astype(np.int32)), dtype=np.float32)
    cids = np.arange(n_obs, dtype=np.int64)

    def _collect_order(loader: SSCMDataLoader) -> np.ndarray:
        parts = [b_obs["cid"] for _, b_obs in loader]
        return np.concatenate(parts)

    loader_a = SSCMDataLoader(
        X,
        batch_size=8,
        shuffle=True,
        shuffle_mode=shuffle_mode,  # type: ignore[arg-type]
        block_rows=16,
        shuffle_buffer_rows=32,
        seed=12345,
        obs_tensors={"cid": cids},
        residence="cpu",
        as_torch=False,
    )
    loader_b = SSCMDataLoader(
        X,
        batch_size=8,
        shuffle=True,
        shuffle_mode=shuffle_mode,  # type: ignore[arg-type]
        block_rows=16,
        shuffle_buffer_rows=32,
        seed=12345,
        obs_tensors={"cid": cids},
        residence="cpu",
        as_torch=False,
    )

    loader_a.set_epoch(0)
    loader_b.set_epoch(0)
    ord_a0 = _collect_order(loader_a)
    ord_b0 = _collect_order(loader_b)
    np.testing.assert_array_equal(ord_a0, ord_b0)
    assert sorted(ord_a0.tolist()) == list(range(n_obs))
    assert not np.array_equal(ord_a0, cids)

    loader_a.set_epoch(1)
    loader_b.set_epoch(1)
    ord_a1 = _collect_order(loader_a)
    ord_b1 = _collect_order(loader_b)
    np.testing.assert_array_equal(ord_a1, ord_b1)
    assert sorted(ord_a1.tolist()) == list(range(n_obs))
    assert not np.array_equal(ord_a0, ord_a1)

    # Resetting back to epoch 0 reproduces `ord_a0` identically
    loader_a.set_epoch(0)
    np.testing.assert_array_equal(_collect_order(loader_a), ord_a0)
