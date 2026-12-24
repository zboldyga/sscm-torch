"""Lazy PyTorch interop, batch carrier types, shared-memory promotion, and `spawn`-safe IPC helpers."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from importlib.util import find_spec
import mmap
from typing import Any, Literal, NamedTuple

import numpy as np
from sscm import SSCMMatrix, Store, TokenBatch, set_num_threads


def _has_torch() -> bool:
    return find_spec("torch") is not None


def _import_torch() -> Any:
    try:
        import torch

        return torch
    except ImportError as exc:
        raise ImportError(
            "PyTorch tensor output requires PyTorch (`pip install 'sscm-torch[torch]'`), or pass `as_torch=False`."
        ) from exc


if _has_torch():
    import torch as _torch_base

    _DatasetBase: type = _torch_base.utils.data.Dataset
    _SamplerBase: type = _torch_base.utils.data.Sampler
    _DataLoaderBase: type = _torch_base.utils.data.DataLoader
else:
    _torch_base = None  # type: ignore[assignment]
    _DatasetBase = object
    _SamplerBase = object
    _DataLoaderBase = object


class _RawCSRBatch(NamedTuple):
    """Worker-safe CSR carrier (`crow_indices`, `col_indices`, `values`, `shape`) for `pin_memory` IPC.

    Avoids calling `.pin_memory()` directly on a CPU `torch.sparse_csr_tensor` (which crashes ATen's
    `SparseCsrTensorImpl`), allowing PyTorch's `pin_memory` thread to pin the three dense 1D arrays
    before the main process wraps `torch.sparse_csr_tensor`.
    """

    crow_indices: Any
    col_indices: Any
    values: Any
    shape: tuple[int, int]


class _PackedStreamPacket(NamedTuple):
    """Compact compressed grid-row packet produced by `num_workers > 0` workers in `residence='stream'`."""

    payload_u8: Any
    nbytes: int
    rbo_u64: Any
    rnnz_u32: Any
    rows_i64: Any
    obs_batch: dict[str, Any] | None


@dataclass
class EpochLoaderStats:
    """Telemetry recorded by `SSCMDataLoader` across the most recent epoch."""

    batches: int = 0
    cells: int = 0
    h2d_payload_bytes: int = 0
    residence: str = "cpu"


# ---------------------------------------------------------------------------
# Shared Memory, Device Conversion & Token Packing Helpers
# ---------------------------------------------------------------------------


_SHM_PROBE_CACHE: list[bool] = []


def _torch_shm_available() -> bool:
    """Probe once whether POSIX `shm_open` (`Tensor.share_memory_()`) is permitted in this environment.

    In restricted containers or macOS Seatbelt sandboxes where `shm_open` raises `RuntimeError`,
    worker processes emit NumPy arrays over the IPC pipe and the main process wraps `torch.from_numpy`
    in `O(1)`, avoiding unhandled `RuntimeError` hangs inside `multiprocessing.queues._feed`.
    """
    if _SHM_PROBE_CACHE:
        return _SHM_PROBE_CACHE[0]
    if not _has_torch():
        _SHM_PROBE_CACHE.append(False)
        return False
    torch = _import_torch()
    try:
        _ = torch.empty(1, dtype=torch.uint8).share_memory_()
        ok = True
    except Exception:
        ok = False
    _SHM_PROBE_CACHE.append(ok)
    return ok


def _share_store_torch_memory(store: Store) -> None:
    """Promote in-RAM framed `Store` buffers to POSIX shared-memory `torch.uint8` tensors (`c_heap_bytes == 0`).

    Allows `spawn` / `forkserver` PyTorch `DataLoader` workers to map the exact same physical pages (`1x` RAM)
    via file-descriptor passing with zero payload copy over IPC pipes. No-op for `mmap`-backed `.sscm` stores.
    """
    if not _has_torch():
        return
    torch = _import_torch()
    pad_bytes = Store.PAD_BYTES
    try:
        d_mv = store.framed_data_view()
        if isinstance(d_mv.obj, mmap.mmap):
            return
        if isinstance(d_mv.obj, torch.Tensor) and d_mv.obj.is_shared():
            return
        a_mv = store.framed_aux_view()
        d_len = len(d_mv)
        a_len = len(a_mv)

        t_data = torch.empty(d_len + pad_bytes, dtype=torch.uint8)
        t_data[d_len:] = 0
        if d_len > 0:
            t_data[:d_len].numpy()[:] = np.frombuffer(d_mv, dtype=np.uint8)
        t_data.share_memory_()

        t_aux = torch.empty(a_len + pad_bytes, dtype=torch.uint8)
        t_aux[a_len:] = 0
        if a_len > 0:
            t_aux[:a_len].numpy()[:] = np.frombuffer(a_mv, dtype=np.uint8)
        t_aux.share_memory_()

        del d_mv, a_mv
        store.rebind_buffers(t_data, t_aux)
    except Exception:
        # Fall back silently if POSIX `/dev/shm` is unavailable in restricted containers
        return


def _same_torch_device(dev_a: Any, dev_b: Any) -> bool:
    return bool(dev_a.type == dev_b.type and (dev_b.index is None or dev_a.index == dev_b.index))


def _cupy_or_np_to_torch(
    arr: Any,
    *,
    device: Any = None,
    non_blocking: bool = True,
    pin_cpu: bool = False,
) -> Any:
    torch = _import_torch()
    if isinstance(arr, torch.Tensor):
        t = arr
    elif hasattr(arr, "__dlpack__") and not isinstance(arr, np.ndarray):
        t = torch.from_dlpack(arr)
    else:
        c_arr = np.ascontiguousarray(arr)
        if not c_arr.flags.writeable:
            c_arr = c_arr.copy()
        t = torch.from_numpy(c_arr)

    cuda_avail = bool(torch.cuda.is_available())
    if device is not None:
        dev = torch.device(device)
        if dev.type == "cuda" and cuda_avail:
            if t.device.type == "cpu":
                if not t.is_pinned():
                    t = t.pin_memory()
                t = t.to(dev, non_blocking=non_blocking)
            elif not _same_torch_device(t.device, dev):
                t = t.to(dev, non_blocking=non_blocking)
        elif dev.type != "cuda" and not _same_torch_device(t.device, dev):
            # Never call `.pin_memory()` on MPS or non-CUDA devices
            t = t.to(dev)
    elif pin_cpu and cuda_avail and t.device.type == "cpu" and not t.is_pinned():
        t = t.pin_memory()
    return t


def _cpu_pack_tokens(
    mat: SSCMMatrix,
    rows: np.ndarray | None = None,
    max_tokens: int | None = None,
    *,
    rank_top: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """CPU token batch builder (`-1` / `0.0f` padded) delegating to `SSCMMatrix.pack_tokens`."""
    if mat.is_transposed:
        mat = mat.copy()
    if rows is not None:
        r_arr = np.ascontiguousarray(rows, dtype=np.int64)
        r_arr.setflags(write=False)
        sub = mat.take_rows(r_arr)
    else:
        sub = mat
    policy: Literal["top_values", "first"] = "top_values" if rank_top else "first"
    tb = sub.pack_tokens(max_tokens=max_tokens, truncate_policy=policy)
    return tb.col_ids, tb.values, tb.lengths


def pack_tokens(
    matrix: SSCMMatrix,
    rows: Sequence[int] | np.ndarray | None = None,
    *,
    max_tokens: int | None = None,
    truncate_policy: Literal["top_values", "first"] = "top_values",
    as_torch: bool = False,
) -> TokenBatch:
    """Pack sparse rows into a padded `(col_ids, values, lengths)` `TokenBatch` (`-1` / `0.0f` padded)."""
    if not isinstance(matrix, SSCMMatrix):
        matrix = SSCMMatrix(matrix)
    if matrix.has_offset:
        raise ValueError("pack_tokens requires a sparse SSCMMatrix without a dense additive offset")
    if matrix.is_transposed:
        matrix = matrix.copy()
    if truncate_policy not in ("top_values", "first"):
        raise ValueError(f"truncate_policy must be 'top_values' or 'first', got {truncate_policy!r}")
    if rows is not None:
        r_arr = np.ascontiguousarray(rows, dtype=np.int64)
        r_arr.setflags(write=False)
        sub = matrix.take_rows(r_arr)
    else:
        sub = matrix
    tb = sub.pack_tokens(max_tokens=max_tokens, truncate_policy=truncate_policy)
    if as_torch:
        return TokenBatch(
            _cupy_or_np_to_torch(tb.col_ids),
            _cupy_or_np_to_torch(tb.values),
            _cupy_or_np_to_torch(tb.lengths),
        )
    return tb


# ---------------------------------------------------------------------------
# Picklable Top-Level Collate & Worker Initializer Functions (`spawn`-safe!)
# ---------------------------------------------------------------------------


class _PipeTensorBox(NamedTuple):
    """Boxes a CPU `torch.Tensor` as a NumPy array when POSIX `shm_open` is blocked in worker containers."""

    arr: np.ndarray


def _box_tensors_for_pipe(obj: Any) -> Any:
    torch = _import_torch()
    if isinstance(obj, torch.Tensor):
        if obj.layout == torch.sparse_csr:
            ip, ix, _ = obj.crow_indices(), obj.col_indices(), obj.values()
            return _RawCSRBatch(
                _PipeTensorBox(ip.detach().cpu().numpy()),
                _PipeTensorBox(ix.detach().cpu().numpy()),
                _PipeTensorBox(obj.values().detach().cpu().numpy()),
                tuple(obj.shape),
            )
        return _PipeTensorBox(obj.detach().cpu().numpy())
    if isinstance(obj, tuple):
        if hasattr(obj, "_fields"):
            return type(obj)(*(_box_tensors_for_pipe(x) for x in obj))
        return tuple(_box_tensors_for_pipe(x) for x in obj)
    if isinstance(obj, list):
        return [_box_tensors_for_pipe(x) for x in obj]
    if isinstance(obj, Mapping):
        return {k: _box_tensors_for_pipe(v) for k, v in obj.items()}
    return obj


def _unbox_tensors_from_pipe(obj: Any) -> Any:
    if isinstance(obj, _PipeTensorBox):
        return _cupy_or_np_to_torch(obj.arr)
    if isinstance(obj, _RawCSRBatch):
        torch = _import_torch()
        return torch.sparse_csr_tensor(
            _unbox_tensors_from_pipe(obj.crow_indices),
            _unbox_tensors_from_pipe(obj.col_indices),
            _unbox_tensors_from_pipe(obj.values),
            size=obj.shape,
        )
    if isinstance(obj, tuple):
        if hasattr(obj, "_fields"):
            return type(obj)(*(_unbox_tensors_from_pipe(x) for x in obj))
        return tuple(_unbox_tensors_from_pipe(x) for x in obj)
    if isinstance(obj, list):
        return [_unbox_tensors_from_pipe(x) for x in obj]
    if isinstance(obj, Mapping):
        return {k: _unbox_tensors_from_pipe(v) for k, v in obj.items()}
    return obj


class _PipeSafeCollateWrapper:
    """Wraps a user `collate_fn` when POSIX `shm_open` is unavailable in restricted containers."""

    def __init__(self, user_collate_fn: Callable[[Any], Any]) -> None:
        self.user_collate_fn = user_collate_fn

    def __call__(self, batch: Any) -> Any:
        return _box_tensors_for_pipe(self.user_collate_fn(batch))


def sscm_collate(batch: Any) -> Any:
    """Default batch-passthrough & `_RawCSRBatch` unwrapper for `SSCMDataset` / `SSCMDataLoader`.

    Top-level named function so `multiprocessing` `spawn` (macOS/Windows) and `forkserver`
    (Python 3.14+) pickle `SSCMDataLoader` cleanly without lambda pickling errors.
    """
    if isinstance(batch, _RawCSRBatch):
        torch = _import_torch()
        return torch.sparse_csr_tensor(
            batch.crow_indices, batch.col_indices, batch.values, size=batch.shape
        )
    if isinstance(batch, tuple) and len(batch) == 2 and isinstance(batch[0], _RawCSRBatch):
        torch = _import_torch()
        csr_t = torch.sparse_csr_tensor(
            batch[0].crow_indices, batch[0].col_indices, batch[0].values, size=batch[0].shape
        )
        return csr_t, batch[1]
    return batch


class _SSCMWorkerInit:
    """Top-level picklable worker initializer preventing C thread oversubscription across `num_workers`."""

    def __init__(self, threads_per_worker: int, user_init_fn: Callable[[int], None] | None = None) -> None:
        self.threads_per_worker = max(1, int(threads_per_worker))
        self.user_init_fn = user_init_fn

    def __call__(self, worker_id: int) -> None:
        set_num_threads(self.threads_per_worker)
        if self.user_init_fn is not None:
            self.user_init_fn(worker_id)
