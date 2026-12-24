"""Multi-source input normalization, map-style `SSCMDataset`, and worker compressed-packet dataset."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping, Sequence
import os
from pathlib import Path
from typing import Any, Literal

import numpy as np
import scipy.sparse as sp
from sscm import (
    BackedAnnData,
    BackedSSCMMatrix,
    SSCMMatrix,
    Store,
    read as sscm_read,
    vstack as sscm_vstack,
)
from sscm.cuda import DeviceSSCMMatrix

from ._tensor import (
    TokenBatch,
    _cupy_or_np_to_torch,
    _DatasetBase,
    _has_torch,
    _import_torch,
    _PackedStreamPacket,
    _RawCSRBatch,
    _share_store_torch_memory,
)


def _is_anndata_obj(obj: Any) -> bool:
    cls_mod = type(obj).__module__
    return cls_mod.startswith("anndata") and hasattr(obj, "obs") and hasattr(obj, "var")


def _is_shard_sequence(obj: Any) -> bool:
    if isinstance(
        obj,
        (
            str,
            bytes,
            os.PathLike,
            np.ndarray,
            sp.spmatrix,
            sp.sparray,
            Store,
            SSCMMatrix,
            DeviceSSCMMatrix,
            BackedSSCMMatrix,
            BackedAnnData,
        ),
    ) or _is_anndata_obj(obj):
        return False
    if not isinstance(obj, Sequence) or len(obj) == 0:
        return False
    first = obj[0]
    return isinstance(
        first,
        (
            str,
            os.PathLike,
            Store,
            SSCMMatrix,
            DeviceSSCMMatrix,
            BackedSSCMMatrix,
            BackedAnnData,
            sp.spmatrix,
            sp.sparray,
        ),
    ) or _is_anndata_obj(first)


def _extract_obs_columns(obs_dfs: list[Any], obs_keys: Sequence[str]) -> dict[str, np.ndarray]:
    import pandas as pd

    full_df = obs_dfs[0] if len(obs_dfs) == 1 else pd.concat(obs_dfs, axis=0, ignore_index=True)
    out: dict[str, np.ndarray] = {}
    for k in obs_keys:
        if k not in full_df.columns:
            raise KeyError(f"obs_key {k!r} not found in obs columns {list(full_df.columns)!r}")
        col = full_df[k]
        if isinstance(col.dtype, pd.CategoricalDtype):
            out[k] = np.ascontiguousarray(col.cat.codes.to_numpy(), dtype=np.int64)
        elif col.dtype == bool or col.dtype == np.bool_:
            out[k] = np.ascontiguousarray(col.to_numpy(dtype=np.bool_))
        elif col.dtype.kind in ("i", "u", "f"):
            out[k] = np.ascontiguousarray(col.to_numpy())
        else:
            cat = pd.Categorical(col)
            out[k] = np.ascontiguousarray(cat.codes, dtype=np.int64)
    return out


def _normalize_single_shard(
    item: Any,
    *,
    layer: str | None = None,
    need_obs: bool = False,
) -> tuple[SSCMMatrix | BackedSSCMMatrix, DeviceSSCMMatrix | None, Any | None]:
    """Return `(shard_matrix, optional_in_dev_matrix, optional_obs_df)` without loading backed payloads."""
    if isinstance(item, (str, os.PathLike)):
        p = Path(item)
        if not p.exists():
            raise FileNotFoundError(f"Dataset path does not exist: {p}")
        opened = sscm_read(p, backed=True)
        return _normalize_single_shard(opened, layer=layer, need_obs=need_obs)

    if isinstance(item, BackedAnnData):
        obs_df = item.obs if need_obs else None
        if layer is not None:
            b_mat = item.layers[layer]
        else:
            if item.X is None:
                raise ValueError(f"BackedAnnData has X=None; specify `layer=...` from {list(item.layers)!r}")
            b_mat = item.X
        if b_mat.can_mmap:
            return b_mat.open_mmap(), None, obs_df
        return b_mat, None, obs_df

    if isinstance(item, BackedSSCMMatrix):
        if layer is not None:
            raise ValueError("`layer` cannot be specified when input is a bare BackedSSCMMatrix")
        if item.can_mmap:
            return item.open_mmap(), None, None
        return item, None, None

    if _is_anndata_obj(item):
        obs_df = item.obs if need_obs else None
        raw_x = item.layers[layer] if layer is not None else item.X
        if raw_x is None:
            raise ValueError("AnnData input has X=None; specify a non-empty `layer`")
        if isinstance(raw_x, (BackedSSCMMatrix, SSCMMatrix, DeviceSSCMMatrix)):
            sh_m, dev_m, _ = _normalize_single_shard(raw_x, layer=None, need_obs=False)
            return sh_m, dev_m, obs_df
        mat = SSCMMatrix(raw_x)
        return mat, None, obs_df

    if layer is not None:
        raise ValueError(f"`layer={layer!r}` requires an AnnData, BackedAnnData, or .h5ad/.zarr path")

    if isinstance(item, DeviceSSCMMatrix):
        cpu_m = item.to_cpu()
        if cpu_m.is_transposed:
            return cpu_m.copy(), None, None
        return cpu_m, item, None

    if isinstance(item, SSCMMatrix):
        return (item.copy() if item.is_transposed else item), None, None

    return SSCMMatrix(item), None, None


def _pack_store_records_host(
    store: Store,
    rows: np.ndarray,
    host_buf: np.ndarray | None = None,
) -> tuple[np.ndarray, int, np.ndarray, np.ndarray]:
    """Pack `rows` from `store` into `(host_buf, nbytes, rbo_u64, rnnz_u32)` via `Store.pack_grid_rows`."""
    rows_i64 = np.ascontiguousarray(rows, dtype=np.int64)
    B = len(rows_i64)
    if host_buf is None:
        avg_b = max(64, int(store.payload_bytes / max(store.n_rows, 1)))
        cap = max(4096, int(B * avg_b * 2) + 512)
        host_buf = np.empty(cap, dtype=np.uint8)
    rbo_h = np.empty(B + 1, dtype=np.uint64)
    rnnz_h = np.empty(B, dtype=np.uint32)
    nbytes = int(store.pack_grid_rows(rows_i64, host_buf, rbo_h, rnnz_h))
    if nbytes < 0:
        host_buf = np.empty(-nbytes + 4096, dtype=np.uint8)
        nbytes = int(store.pack_grid_rows(rows_i64, host_buf, rbo_h, rnnz_h))
    return host_buf, nbytes, rbo_h, rnnz_h


class SSCMDataset(_DatasetBase):
    """PyTorch-native Map-style dataset over in-memory, `mmap`, backed, or multi-shard `SSCM` matrices.

    Supports single-item indexing (`ds[i]`), vectorized PyTorch 2.x batch fetching (`ds.__getitems__(rows)`),
    and `num_workers > 0` multiprocessing under both `fork` and `spawn` (`sscm_collate`).
    """

    def __init__(
        self,
        data: Any,
        *,
        cols: Sequence[int] | np.ndarray | None = None,
        mode: Literal["dense", "csr", "tokens"] = "dense",
        max_tokens: int | None = None,
        truncate_policy: Literal["top_values", "first"] = "top_values",
        obs_tensors: Mapping[str, Any] | None = None,
        obs_keys: Sequence[str] | None = None,
        layer: str | None = None,
        dtype: Any = None,
        as_torch: bool | None = None,
        block_rows: int = 4096,
        max_cached_blocks: int = 24,
    ) -> None:
        if data is None:
            raise TypeError("SSCMDataset requires `data`")
        src = data

        if mode not in ("dense", "csr", "tokens"):
            raise ValueError(f"Unknown mode={mode!r}; expected 'dense', 'csr', or 'tokens'")
        if truncate_policy not in ("top_values", "first"):
            raise ValueError(f"truncate_policy must be 'top_values' or 'first', got {truncate_policy!r}")

        self.mode: Literal["dense", "csr", "tokens"] = mode
        self.max_tokens = max_tokens
        self.truncate_policy: Literal["top_values", "first"] = truncate_policy
        self.as_torch = _has_torch() if as_torch is None else bool(as_torch)
        if self.as_torch:
            _ = _import_torch()
        self.block_rows = max(1, int(block_rows))
        self.max_cached_blocks = max(2, int(max_cached_blocks))
        self._worker_safe_csr = False
        self._for_user_collate = False

        need_obs = obs_keys is not None and len(obs_keys) > 0
        raw_items = list(src) if _is_shard_sequence(src) else [src]
        shards_raw: list[SSCMMatrix | BackedSSCMMatrix] = []
        obs_dfs: list[Any] = []
        in_dev: DeviceSSCMMatrix | None = None

        for idx_s, item in enumerate(raw_items):
            sh_m, dev_m, o_df = _normalize_single_shard(item, layer=layer, need_obs=need_obs)
            if len(raw_items) == 1:
                in_dev = dev_m
            if need_obs:
                if o_df is None:
                    raise ValueError(
                        f"`obs_keys={list(obs_keys or ())!r}` requested, but shard {idx_s} has no `.obs` table"
                    )
                obs_dfs.append(o_df)
            shards_raw.append(sh_m)

        base_cols = shards_raw[0].shape[1]
        for idx_s, sh in enumerate(shards_raw[1:], start=1):
            if sh.shape[1] != base_cols:
                raise ValueError(
                    f"All shards must have matching n_vars; shard 0 has {base_cols}, shard {idx_s} has {sh.shape[1]}"
                )

        col_sel: np.ndarray | None = None
        if cols is not None:
            c_arr = np.asarray(cols)
            if c_arr.dtype == np.bool_:
                if c_arr.ndim != 1 or len(c_arr) != base_cols:
                    raise IndexError(f"Boolean cols mask shape {c_arr.shape} does not match {base_cols} columns")
                col_sel = np.flatnonzero(c_arr).astype(np.int64)
            else:
                col_sel = np.ascontiguousarray(c_arr, dtype=np.int64)
            col_sel.setflags(write=False)

        tgt_dtype = np.dtype(dtype) if dtype is not None else None
        if tgt_dtype == np.dtype("float16"):
            tgt_dtype = np.dtype("float32")

        processed_shards: list[SSCMMatrix | BackedSSCMMatrix] = []
        for sh in shards_raw:
            cur = sh[:, col_sel] if col_sel is not None else sh
            if isinstance(cur, SSCMMatrix) and tgt_dtype is not None:
                cur = cur.astype(tgt_dtype)
            processed_shards.append(cur)

        self._shards: list[SSCMMatrix | BackedSSCMMatrix] = processed_shards
        self._target_dtype: np.dtype | None = tgt_dtype
        self._in_dev_matrix: DeviceSSCMMatrix | None = in_dev if col_sel is None else None
        self._col_sel: np.ndarray | None = col_sel

        lengths = [int(s.shape[0]) for s in self._shards]
        self._shard_offsets = np.zeros(len(self._shards) + 1, dtype=np.int64)
        if lengths:
            np.cumsum(lengths, dtype=np.int64, out=self._shard_offsets[1:])
        self.n_obs = int(self._shard_offsets[-1])
        self.n_vars = int(self._shards[0].shape[1]) if self._shards else 0
        self.is_backed = any(isinstance(s, BackedSSCMMatrix) for s in self._shards)
        self.matrix: Any = self._shards[0] if len(self._shards) == 1 else None

        merged_obs: dict[str, Any] = {}
        if need_obs and obs_keys is not None:
            merged_obs.update(_extract_obs_columns(obs_dfs, obs_keys))
        if obs_tensors is not None:
            for k, v in obs_tensors.items():
                v_len = int(v.shape[0]) if hasattr(v, "shape") else len(v)
                if v_len != self.n_obs:
                    raise ValueError(f"obs_tensors[{k!r}] has length {v_len}, expected n_obs={self.n_obs}")
                merged_obs[k] = v
        self.obs_tensors: dict[str, Any] | None = merged_obs if merged_obs else None
        self._block_cache: OrderedDict[tuple[int, int], SSCMMatrix] = OrderedDict()

    @property
    def shape(self) -> tuple[int, int]:
        return (self.n_obs, self.n_vars)

    @property
    def dtype(self) -> np.dtype:
        if self._target_dtype is not None:
            return self._target_dtype
        return self._shards[0].dtype if self._shards else np.dtype("float32")

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state["_in_dev_matrix"] = None
        state["_block_cache"] = OrderedDict()
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._block_cache = OrderedDict()

    def _share_memory_for_workers(self) -> None:
        for sh in self._shards:
            if isinstance(sh, SSCMMatrix):
                _share_store_torch_memory(sh.store)

    def _clone_for_workers(
        self,
        *,
        worker_safe_csr: bool,
        for_user_collate: bool,
        worker_as_torch: bool | None = None,
    ) -> SSCMDataset:
        clone = SSCMDataset.__new__(SSCMDataset)
        clone.__dict__.update(self.__dict__)
        clone._in_dev_matrix = None
        clone._block_cache = OrderedDict()
        clone._worker_safe_csr = bool(worker_safe_csr)
        clone._for_user_collate = bool(for_user_collate)
        if worker_as_torch is not None:
            clone.as_torch = bool(worker_as_torch)
        return clone

    def __len__(self) -> int:
        return self.n_obs

    def _materialize_backed_rows(self, shard_id: int, shard: BackedSSCMMatrix, local_rows: np.ndarray) -> SSCMMatrix:
        """Fetch `local_rows` from `shard`, using coalesced block caching when batch density is block-clustered."""
        m = len(local_rows)
        if m == 0:
            sub0 = shard[:0].to_memory()
            return sub0.astype(self._target_dtype) if self._target_dtype is not None else sub0

        blk_r = self.block_rows
        blk_ids = local_rows // blk_r
        u_blks = np.unique(blk_ids)
        all_cached = all((shard_id, int(b)) in self._block_cache for b in u_blks)

        use_cache = all_cached or (
            m >= 16 and len(u_blks) <= self.max_cached_blocks and (m / max(1, len(u_blks))) >= 4.0
        )
        if not use_cache:
            sub = shard[local_rows].to_memory()
            return sub.astype(self._target_dtype) if self._target_dtype is not None else sub

        missing = [int(b) for b in u_blks if (shard_id, int(b)) not in self._block_cache]
        n_sh = shard.shape[0]
        if missing:
            parts = [np.arange(b * blk_r, min((b + 1) * blk_r, n_sh), dtype=np.int64) for b in missing]
            union_rows = parts[0] if len(parts) == 1 else np.concatenate(parts)
            union_rows.setflags(write=False)
            loaded_union = shard[union_rows].to_memory()
            if self._target_dtype is not None:
                loaded_union = loaded_union.astype(self._target_dtype)
            cur = 0
            for b, p_arr in zip(missing, parts, strict=True):
                plen = len(p_arr)
                blk_mat = loaded_union if len(missing) == 1 else loaded_union[cur : cur + plen].copy()
                cur += plen
                while len(self._block_cache) >= self.max_cached_blocks:
                    self._block_cache.popitem(last=False)
                self._block_cache[(shard_id, b)] = blk_mat

        for b in u_blks:
            self._block_cache.move_to_end((shard_id, int(b)))

        if len(u_blks) == 1:
            b0 = int(u_blks[0])
            rel = np.ascontiguousarray(local_rows - b0 * blk_r, dtype=np.int64)
            rel.setflags(write=False)
            b_mat = self._block_cache[(shard_id, b0)]
            return b_mat.take_rows(rel)

        win_mats = [self._block_cache[(shard_id, int(b))] for b in u_blks]
        win_offs = np.zeros(len(u_blks) + 1, dtype=np.int64)
        for idx_b, wm in enumerate(win_mats):
            win_offs[idx_b + 1] = win_offs[idx_b] + wm.shape[0]
        comb = sscm_vstack(win_mats)
        pos_in_u = np.searchsorted(u_blks, blk_ids)
        rel_in_comb = np.ascontiguousarray(win_offs[pos_in_u] + (local_rows - blk_ids * blk_r), dtype=np.int64)
        rel_in_comb.setflags(write=False)
        return comb.take_rows(rel_in_comb)

    def _fetch_submatrix(self, rows: np.ndarray) -> SSCMMatrix:
        """Return an in-memory `SSCMMatrix` for global `int64` `rows` across 1 or more shards."""
        if len(rows) > 0:
            r_min = int(rows.min())
            r_max = int(rows.max())
            if r_min < 0 or r_max >= self.n_obs:
                raise IndexError(f"Row index out of bounds for dataset with n_obs={self.n_obs}")

        if len(self._shards) == 1:
            sh0 = self._shards[0]
            if isinstance(sh0, SSCMMatrix):
                return sh0.take_rows(rows)
            return self._materialize_backed_rows(0, sh0, rows)

        if len(rows) == 0:
            sh0 = self._shards[0]
            sub0 = sh0[:0] if isinstance(sh0, SSCMMatrix) else sh0[:0].to_memory()
            return sub0.astype(self._target_dtype) if self._target_dtype is not None else sub0

        shard_ids = np.searchsorted(self._shard_offsets[1:], rows, side="right")
        u_shards = np.unique(shard_ids)
        if len(u_shards) == 1:
            sid = int(u_shards[0])
            loc = np.ascontiguousarray(rows - self._shard_offsets[sid], dtype=np.int64)
            loc.setflags(write=False)
            sh = self._shards[sid]
            if isinstance(sh, SSCMMatrix):
                return sh.take_rows(loc)
            return self._materialize_backed_rows(sid, sh, loc)

        parts: list[SSCMMatrix] = []
        order_positions: list[np.ndarray] = []
        for sid_v in u_shards:
            sid = int(sid_v)
            mask_pos = np.flatnonzero(shard_ids == sid)
            loc = np.ascontiguousarray(rows[mask_pos] - self._shard_offsets[sid], dtype=np.int64)
            loc.setflags(write=False)
            sh = self._shards[sid]
            sub_m = sh.take_rows(loc) if isinstance(sh, SSCMMatrix) else self._materialize_backed_rows(sid, sh, loc)
            parts.append(sub_m)
            order_positions.append(mask_pos)

        stacked = sscm_vstack(parts)
        inv_perm = np.empty(len(rows), dtype=np.int64)
        cur = 0
        for pos_arr in order_positions:
            ln = len(pos_arr)
            inv_perm[pos_arr] = np.arange(cur, cur + ln, dtype=np.int64)
            cur += ln
        inv_perm.setflags(write=False)
        return stacked.take_rows(inv_perm)

    def __getitem__(self, idx: int) -> Any:
        i = int(idx)
        if i < 0:
            i += self.n_obs
        if i < 0 or i >= self.n_obs:
            raise IndexError(f"Index {idx} out of bounds for SSCMDataset of length {self.n_obs}")
        prev_u = self._for_user_collate
        prev_w = self._worker_safe_csr
        self._for_user_collate = False
        self._worker_safe_csr = False
        try:
            batch = self.__getitems__([i])
        finally:
            self._for_user_collate = prev_u
            self._worker_safe_csr = prev_w
        if self.obs_tensors is not None:
            x_part, obs_part = batch
            obs_single = {k: v[0] for k, v in obs_part.items()}
            if self.mode == "tokens":
                return TokenBatch(x_part[0][0], x_part[1][0], x_part[2][0]), obs_single
            if self.mode == "dense":
                return x_part[0], obs_single
            return x_part, obs_single
        if self.mode == "tokens":
            return TokenBatch(batch[0][0], batch[1][0], batch[2][0])
        if self.mode == "dense":
            return batch[0]
        return batch

    def __getitems__(self, indices: Sequence[int] | np.ndarray) -> Any:
        if self._for_user_collate:
            return [self[int(i)] for i in indices]

        if (
            type(indices) is np.ndarray
            and indices.dtype == np.int64
            and indices.ndim == 1
            and indices.flags.c_contiguous
        ):
            if indices.flags.writeable:
                rows = indices.copy()
                rows.setflags(write=False)
            else:
                rows = indices
        else:
            rows = np.ascontiguousarray(indices, dtype=np.int64)
            rows.setflags(write=False)

        sub = self._fetch_submatrix(rows)

        if self.mode == "dense":
            arr = sub.toarray()
            out_x: Any = _cupy_or_np_to_torch(arr) if self.as_torch else arr
        elif self.mode == "csr":
            if self.as_torch:
                ip, ix, iv = sub.tocsr_arrays(indptr_int64=False)
                idx_dt = np.int64 if (ip.dtype == np.int64 or ix.dtype == np.int64) else np.int32
                ip_c = np.ascontiguousarray(ip, dtype=idx_dt)
                ix_c = np.ascontiguousarray(ix, dtype=idx_dt)
                iv_c = np.ascontiguousarray(iv)
                torch = _import_torch()
                t_ip = torch.from_numpy(ip_c.copy() if not ip_c.flags.writeable else ip_c)
                t_ix = torch.from_numpy(ix_c.copy() if not ix_c.flags.writeable else ix_c)
                t_iv = torch.from_numpy(iv_c.copy() if not iv_c.flags.writeable else iv_c)
                if self._worker_safe_csr:
                    out_x = _RawCSRBatch(t_ip, t_ix, t_iv, sub.shape)
                else:
                    out_x = torch.sparse_csr_tensor(t_ip, t_ix, t_iv, size=sub.shape)
            else:
                ip, ix, iv = sub.tocsr_arrays(indptr_int64=True)
                out_x = (
                    np.ascontiguousarray(ip, dtype=np.int64),
                    np.ascontiguousarray(ix),
                    np.ascontiguousarray(iv),
                )
        elif self.mode == "tokens":
            tb = sub.pack_tokens(max_tokens=self.max_tokens, truncate_policy=self.truncate_policy)
            if self.as_torch:
                out_x = TokenBatch(
                    _cupy_or_np_to_torch(tb.col_ids),
                    _cupy_or_np_to_torch(tb.values),
                    _cupy_or_np_to_torch(tb.lengths),
                )
            else:
                out_x = tb
        else:
            raise ValueError(f"Unknown mode={self.mode!r}; expected 'dense', 'csr', or 'tokens'")

        if self.obs_tensors is None:
            return out_x

        obs_batch: dict[str, Any] = {}
        for k, v in self.obs_tensors.items():
            if hasattr(v, "index_select") and self.as_torch:
                torch = _import_torch()
                r_idx = torch.from_numpy(np.array(rows, copy=True)).to(v.device)
                obs_batch[k] = v.index_select(0, r_idx)
            else:
                arr_v = np.asarray(v)[rows]
                obs_batch[k] = _cupy_or_np_to_torch(arr_v) if self.as_torch else arr_v
        return out_x, obs_batch


class _StreamPacketDataset(_DatasetBase):
    """Packs compact compressed cell records (`~2-8 MB`) inside CPU workers (zero CUDA calls in workers!)."""

    def __init__(
        self,
        cpu_matrix: SSCMMatrix,
        obs_tensors: Mapping[str, Any] | None,
        *,
        batch_size: int,
        as_torch: bool,
    ) -> None:
        self.cpu_matrix = cpu_matrix
        self.obs_tensors = dict(obs_tensors) if obs_tensors is not None else None
        self.batch_size = max(1, int(batch_size))
        self.as_torch = bool(as_torch)

    def __len__(self) -> int:
        return int(self.cpu_matrix.shape[0])

    def __getitem__(self, idx: int) -> _PackedStreamPacket:
        return self.__getitems__([int(idx)])

    def __getitems__(self, indices: Sequence[int] | np.ndarray) -> _PackedStreamPacket:
        rows = np.ascontiguousarray(indices, dtype=np.int64)
        host_buf, nbytes, rbo_h, rnnz_h = _pack_store_records_host(self.cpu_matrix.store, rows)
        pay_out = host_buf[:nbytes]

        obs_b: dict[str, Any] | None = None
        if self.obs_tensors is not None:
            obs_b = {}
            for k, v in self.obs_tensors.items():
                arr_v = np.asarray(v)[rows]
                obs_b[k] = _cupy_or_np_to_torch(arr_v) if self.as_torch else arr_v

        if self.as_torch:
            torch = _import_torch()
            return _PackedStreamPacket(
                torch.from_numpy(pay_out),
                nbytes,
                torch.from_numpy(rbo_h.view(np.int64)),
                torch.from_numpy(rnnz_h.view(np.int32)),
                torch.from_numpy(rows),
                obs_b,
            )
        return _PackedStreamPacket(pay_out, nbytes, rbo_h, rnnz_h, rows, obs_b)
