"""PyTorch-native `SSCMDataLoader` (`torch.utils.data.DataLoader` subclass) and shared CUDA stream prefetcher."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
import math
import os
from typing import Any, Literal

import numpy as np
from sscm import BackedSSCMMatrix, SSCMMatrix, usable_cpus, vstack as sscm_vstack
from sscm.cuda import (
    CupyBackend,
    DeviceSSCMMatrix,
    EmuBackend,
    StreamDecodeMeta,
    build_stream_decode_meta,
    decode_packed_batch,
    get_backend,
    is_available as cuda_is_available,
)

from ._dataset import SSCMDataset, _pack_store_records_host, _StreamPacketDataset
from ._shuffler import _build_epoch_row_order, _make_epoch_rng, _SSCMSampler
from ._tensor import (
    EpochLoaderStats,
    TokenBatch,
    _cupy_or_np_to_torch,
    _DataLoaderBase,
    _has_torch,
    _import_torch,
    _PackedStreamPacket,
    _PipeSafeCollateWrapper,
    _RawCSRBatch,
    _same_torch_device,
    _share_store_torch_memory,
    _SSCMWorkerInit,
    _torch_shm_available,
    _unbox_tensors_from_pipe,
    sscm_collate,
)


def _call_decode_packed_batch(
    meta: StreamDecodeMeta,
    *,
    W_batch: Any,
    nwords: int,
    rbo_batch: Any,
    row_nnz_batch: Any | None,
    nslot: int,
    mode: Literal["dense", "csr", "tokens"],
    pipe: Any,
    batch_rows_h: np.ndarray,
    cols_h: np.ndarray | None,
    max_tokens: int | None,
    truncate_policy: Literal["top_values", "first"],
    dtype: Any,
    stream: Any,
    check_errors: bool,
) -> Any:
    """Invoke `sscm.cuda.decode_packed_batch` with a `StreamDecodeMeta` descriptor."""
    return decode_packed_batch(
        meta,
        W_batch=W_batch,
        nwords=nwords,
        rbo_batch=rbo_batch,
        row_nnz_batch=row_nnz_batch,
        nslot=nslot,
        mode=mode,
        pipe=pipe,
        batch_rows_h=batch_rows_h,
        cols_h=cols_h,
        max_tokens=max_tokens,
        truncate_policy=truncate_policy,
        dtype=dtype,
        stream=stream,
        check_errors=check_errors,
    )


class _CudaPinnedStreamRunner:
    """Reusable 2-slot pinned-host -> CUDA `prefetch_stream` + `Event` double-buffered batch decoder."""

    def __init__(
        self,
        backend: CupyBackend,
        device_str: str,
        device_id: int,
        *,
        bs_cap: int,
        init_cap: int = 1 << 20,
    ) -> None:
        torch = _import_torch()
        tdev = torch.device(device_str)
        b_max = max(int(bs_cap), 1)
        cap0 = max(int(init_cap), 4096)
        self.backend = backend
        self.tdev = tdev
        self.device_id = int(device_id)
        self.b_max = b_max
        self.prefetch_stream = torch.cuda.Stream(device=tdev)
        self.pin_pay = [torch.empty(cap0, dtype=torch.uint8, pin_memory=True) for _ in range(2)]
        self.pin_rbo = [torch.empty(b_max + 1, dtype=torch.int64, pin_memory=True) for _ in range(2)]
        self.pin_rnnz = [torch.empty(b_max, dtype=torch.int32, pin_memory=True) for _ in range(2)]
        self.gpu_pay = [torch.empty(cap0, dtype=torch.uint8, device=tdev) for _ in range(2)]
        self.gpu_rbo = [torch.empty(b_max + 1, dtype=torch.int64, device=tdev) for _ in range(2)]
        self.gpu_rnnz = [torch.empty(b_max, dtype=torch.int32, device=tdev) for _ in range(2)]
        self.slot_events = [torch.cuda.Event() for _ in range(2)]
        self.slot_main_ev = [torch.cuda.Event() for _ in range(2)]

    def iter_batches(
        self,
        loader: SSCMDataLoader,
        mat: SSCMMatrix,
        meta: StreamDecodeMeta,
        local_batches: Sequence[np.ndarray],
        global_batches: Sequence[np.ndarray],
        *,
        cols_h: np.ndarray | None,
        stats: EpochLoaderStats,
    ) -> Iterator[Any]:
        if not local_batches:
            return
        torch = _import_torch()
        cp = self.backend.cp
        tdev = self.tdev
        prefetch_stream = self.prefetch_stream
        st = mat.store

        def _stage_and_decode(
            slot: int,
            loc_rows: np.ndarray,
            glb_rows: np.ndarray,
            *,
            async_mode: bool,
        ) -> tuple[Any, dict[str, Any] | None]:
            self.slot_events[slot].synchronize()
            B = len(loc_rows)
            if self.pin_rnnz[slot].shape[0] < B:
                need_b = max(B, self.b_max)
                self.pin_rbo[slot] = torch.empty(need_b + 1, dtype=torch.int64, pin_memory=True)
                self.pin_rnnz[slot] = torch.empty(need_b, dtype=torch.int32, pin_memory=True)
                self.gpu_rbo[slot] = torch.empty(need_b + 1, dtype=torch.int64, device=tdev)
                self.gpu_rnnz[slot] = torch.empty(need_b, dtype=torch.int32, device=tdev)

            p_rbo_t = self.pin_rbo[slot][: B + 1]
            p_rnnz_t = self.pin_rnnz[slot][: max(B, 1)]
            rbo_h = p_rbo_t.numpy().view(np.uint64)
            rnnz_h = p_rnnz_t[:B].numpy().view(np.uint32)
            p_buf = self.pin_pay[slot]
            nbytes = int(st.pack_grid_rows(loc_rows, p_buf.numpy(), rbo_h, rnnz_h))
            if nbytes < 0:
                need = -nbytes + 65536
                self.pin_pay[slot] = p_buf = torch.empty(need, dtype=torch.uint8, pin_memory=True)
                self.gpu_pay[slot] = torch.empty(need, dtype=torch.uint8, device=tdev)
                nbytes = int(st.pack_grid_rows(loc_rows, p_buf.numpy(), rbo_h, rnnz_h))

            stats.h2d_payload_bytes += nbytes + rbo_h.nbytes + rnnz_h.nbytes

            if async_mode:
                with torch.cuda.stream(prefetch_stream), self.backend.stream_context(prefetch_stream):
                    g_slice = self.gpu_pay[slot][:nbytes]
                    g_slice.copy_(p_buf[:nbytes], non_blocking=True)
                    g_rbo = self.gpu_rbo[slot][: B + 1]
                    g_rbo.copy_(p_rbo_t, non_blocking=True)
                    g_rnnz = self.gpu_rnnz[slot][: max(B, 1)]
                    if B > 0:
                        g_rnnz[:B].copy_(p_rnnz_t[:B], non_blocking=True)
                    self.slot_events[slot].record(prefetch_stream)
                    W_d = cp.from_dlpack(g_slice).view(cp.uint64)
                    rbo_d = cp.from_dlpack(g_rbo).view(cp.uint64)
                    rnnz_d = cp.from_dlpack(g_rnnz).view(cp.uint32)[:B]
                    raw = _call_decode_packed_batch(
                        meta,
                        W_batch=W_d,
                        nwords=nbytes // 8,
                        rbo_batch=rbo_d,
                        row_nnz_batch=rnnz_d,
                        nslot=B,
                        mode=loader.mode,
                        pipe=mat.pipeline,
                        batch_rows_h=loc_rows,
                        cols_h=cols_h,
                        max_tokens=loader.max_tokens,
                        truncate_policy=loader.truncate_policy,
                        dtype=mat.dtype,
                        stream=prefetch_stream,
                        check_errors=False,
                    )
                    x_out = loader._wrap_output(raw, B)
                    obs_out = loader._gather_obs(glb_rows, stream=prefetch_stream, slot=slot)
                return x_out, obs_out

            g_slice = self.gpu_pay[slot][:nbytes]
            g_slice.copy_(p_buf[:nbytes], non_blocking=False)
            g_rbo = self.gpu_rbo[slot][: B + 1]
            g_rbo.copy_(p_rbo_t, non_blocking=False)
            g_rnnz = self.gpu_rnnz[slot][: max(B, 1)]
            if B > 0:
                g_rnnz[:B].copy_(p_rnnz_t[:B], non_blocking=False)
            with cp.cuda.Device(self.device_id):
                W_d = cp.from_dlpack(g_slice).view(cp.uint64)
                rbo_d = cp.from_dlpack(g_rbo).view(cp.uint64)
                rnnz_d = cp.from_dlpack(g_rnnz).view(cp.uint32)[:B]
            raw = _call_decode_packed_batch(
                meta,
                W_batch=W_d,
                nwords=nbytes // 8,
                rbo_batch=rbo_d,
                row_nnz_batch=rnnz_d,
                nslot=B,
                mode=loader.mode,
                pipe=mat.pipeline,
                batch_rows_h=loc_rows,
                cols_h=cols_h,
                max_tokens=loader.max_tokens,
                truncate_policy=loader.truncate_policy,
                dtype=mat.dtype,
                stream=None,
                check_errors=True,
            )
            return loader._wrap_output(raw, B), loader._gather_obs(glb_rows, slot=slot)

        async_ok = loader.mode == "dense" or (loader.mode == "tokens" and loader.max_tokens is not None)
        if not async_ok or len(local_batches) == 1:
            for i, (loc_r, glb_r) in enumerate(zip(local_batches, global_batches, strict=True)):
                x_out, obs_out = _stage_and_decode(i % 2, loc_r, glb_r, async_mode=False)
                stats.batches += 1
                stats.cells += len(loc_r)
                yield loader._finalize_item(x_out, obs_out)
            return

        slot_hold: list[Any] = [None, None]
        try:
            next_pair = _stage_and_decode(0, local_batches[0], global_batches[0], async_mode=True)
            for idx in range(len(local_batches)):
                main_stream = torch.cuda.current_stream(tdev)
                main_stream.wait_stream(prefetch_stream)
                cur_x, cur_obs = next_pair
                cur_slot = idx % 2
                stats.batches += 1
                stats.cells += len(local_batches[idx])
                if idx + 1 < len(local_batches):
                    nxt_slot = (idx + 1) % 2
                    if idx + 1 >= 2:
                        prefetch_stream.wait_event(self.slot_main_ev[nxt_slot])
                        slot_hold[nxt_slot] = None
                    next_pair = _stage_and_decode(
                        nxt_slot, local_batches[idx + 1], global_batches[idx + 1], async_mode=True
                    )
                slot_hold[cur_slot] = (cur_x, cur_obs)
                yield loader._finalize_item(cur_x, cur_obs)
                self.slot_main_ev[cur_slot].record(torch.cuda.current_stream(tdev))
        finally:
            prefetch_stream.synchronize()
            slot_hold[0] = None
            slot_hold[1] = None


_DEFAULT_BS_SENTINEL: Any = object()


class SSCMDataLoader(_DataLoaderBase):
    """PyTorch-native `DataLoader` subclass for `SSCMMatrix`, `DeviceSSCMMatrix`, `AnnData`, and backed stores.

    Inherits from `torch.utils.data.DataLoader` whenever PyTorch is installed (`isinstance(loader, DataLoader)`),
    supporting `num_workers >= 0`, `pin_memory`, `sampler` / `DistributedSampler`, `batch_sampler`, multi-GPU
    `DDP` deterministic epoch partitioning, `.set_epoch(epoch)`, Apple Silicon `device="mps"`, and disk-streaming
    `block` reservoir shuffling.
    """

    def __init__(
        self,
        dataset: Any,
        batch_size: Any = _DEFAULT_BS_SENTINEL,
        shuffle: bool | None = None,
        sampler: Any = None,
        batch_sampler: Any = None,
        num_workers: int = 0,
        collate_fn: Any = None,
        pin_memory: bool = False,
        drop_last: bool = False,
        timeout: float = 0,
        worker_init_fn: Any = None,
        multiprocessing_context: Any = None,
        generator: Any = None,
        *,
        prefetch_factor: int | None = None,
        persistent_workers: bool = False,
        pin_memory_device: str = "",
        in_order: bool = True,
        seed: int = 0,
        shuffle_mode: Literal["auto", "global", "block"] = "auto",
        shuffle_buffer_rows: int = 65536,
        block_rows: int = 4096,
        cols: Sequence[int] | np.ndarray | None = None,
        mode: Literal["dense", "csr", "tokens"] | None = None,
        max_tokens: int | None = None,
        truncate_policy: Literal["top_values", "first"] | None = None,
        obs_tensors: Mapping[str, Any] | None = None,
        obs_keys: Sequence[str] | None = None,
        layer: str | None = None,
        residence: Literal["auto", "vram", "stream", "cpu"] = "auto",
        device: str | int | Any | None = None,
        max_vram_store_bytes: int = 6 << 30,
        dtype: Any = None,
        backend: str | CupyBackend | EmuBackend | None = None,
        as_torch: bool | None = None,
        rank: int | None = None,
        world_size: int | None = None,
    ) -> None:
        if dataset is None:
            raise TypeError("SSCMDataLoader requires `dataset`")
        raw_src = dataset

        if batch_sampler is not None:
            if batch_size is not _DEFAULT_BS_SENTINEL or shuffle is True or sampler is not None or drop_last:
                raise ValueError(
                    "batch_sampler option is mutually exclusive with batch_size, shuffle, sampler, and drop_last"
                )
            eff_batch_size: int | None = None
            eff_shuffle = False
        else:
            if sampler is not None and shuffle is True:
                raise ValueError("sampler option is mutually exclusive with shuffle")
            eff_shuffle = False if shuffle is None else bool(shuffle)
            if batch_size is _DEFAULT_BS_SENTINEL:
                eff_batch_size = 1024
            elif batch_size is None:
                if drop_last:
                    raise ValueError(
                        "batch_size=None option disables auto-batching and is mutually exclusive with drop_last"
                    )
                eff_batch_size = None
            else:
                if int(batch_size) <= 0:
                    raise ValueError(f"batch_size must be >= 1, got {batch_size}")
                eff_batch_size = int(batch_size)

        if num_workers < 0:
            raise ValueError(f"num_workers must be >= 0, got {num_workers}")
        if shuffle_mode not in ("auto", "global", "block"):
            raise ValueError(f"shuffle_mode must be 'auto', 'global', or 'block', got {shuffle_mode!r}")
        if residence not in ("auto", "vram", "stream", "cpu"):
            raise ValueError(f"residence must be 'auto', 'vram', 'stream', or 'cpu', got {residence!r}")
        if block_rows <= 0:
            raise ValueError(f"block_rows must be >= 1, got {block_rows}")
        if shuffle_buffer_rows <= 0:
            raise ValueError(f"shuffle_buffer_rows must be >= 1, got {shuffle_buffer_rows}")

        # Build or adapt `SSCMDataset`
        if isinstance(raw_src, SSCMDataset):
            eff_mode: Literal["dense", "csr", "tokens"] = raw_src.mode if mode is None else mode
            eff_max_tok = raw_src.max_tokens if max_tokens is None else max_tokens
            eff_trunc: Literal["top_values", "first"] = (
                raw_src.truncate_policy if truncate_policy is None else truncate_policy
            )
            eff_as_torch = raw_src.as_torch if as_torch is None else bool(as_torch)
            if (
                cols is not None
                or dtype is not None
                or obs_tensors is not None
                or obs_keys is not None
                or layer is not None
                or eff_mode != raw_src.mode
                or eff_max_tok != raw_src.max_tokens
                or eff_trunc != raw_src.truncate_policy
                or eff_as_torch != raw_src.as_torch
            ):
                merged_obs_in: dict[str, Any] = {}
                if raw_src.obs_tensors is not None:
                    merged_obs_in.update(raw_src.obs_tensors)
                if obs_tensors is not None:
                    merged_obs_in.update(obs_tensors)
                sscm_ds = SSCMDataset(
                    raw_src._shards if len(raw_src._shards) > 1 else raw_src._shards[0],
                    cols=cols,
                    mode=eff_mode,
                    max_tokens=eff_max_tok,
                    truncate_policy=eff_trunc,
                    obs_tensors=merged_obs_in if merged_obs_in else None,
                    obs_keys=obs_keys,
                    layer=layer,
                    dtype=dtype,
                    as_torch=eff_as_torch,
                    block_rows=block_rows,
                    max_cached_blocks=max(8, math.ceil(shuffle_buffer_rows / block_rows) + 4),
                )
            else:
                sscm_ds = raw_src
                sscm_ds.block_rows = int(block_rows)
                sscm_ds.max_cached_blocks = max(
                    sscm_ds.max_cached_blocks, math.ceil(shuffle_buffer_rows / block_rows) + 4
                )
            in_dev_mat = raw_src._in_dev_matrix if cols is None and dtype is None else None
            raw_single_mat: SSCMMatrix | None = (
                sscm_ds._shards[0]
                if (len(sscm_ds._shards) == 1 and isinstance(sscm_ds._shards[0], SSCMMatrix))
                else None
            )
            cols_for_gpu: np.ndarray | None = None
        else:
            eff_mode = "dense" if mode is None else mode
            eff_max_tok = max_tokens
            eff_trunc = "top_values" if truncate_policy is None else truncate_policy
            eff_as_torch = _has_torch() if as_torch is None else bool(as_torch)
            if eff_mode not in ("dense", "csr", "tokens"):
                raise ValueError(f"mode must be 'dense', 'csr', or 'tokens', got {eff_mode!r}")

            if isinstance(raw_src, DeviceSSCMMatrix):
                in_dev_mat = raw_src
                raw_single_mat = raw_src.to_cpu()
                if raw_single_mat.is_transposed:
                    raw_single_mat = raw_single_mat.copy()
                    in_dev_mat = None
                if dtype is not None:
                    raw_single_mat = raw_single_mat.astype(dtype)
                    if in_dev_mat is not None:
                        in_dev_mat = in_dev_mat.astype(dtype)
            elif isinstance(raw_src, SSCMMatrix):
                in_dev_mat = None
                raw_single_mat = raw_src.copy() if raw_src.is_transposed else raw_src
                if dtype is not None:
                    raw_single_mat = raw_single_mat.astype(dtype)
            else:
                in_dev_mat = None
                raw_single_mat = None

            sscm_ds = SSCMDataset(
                raw_single_mat if raw_single_mat is not None else raw_src,
                cols=cols,
                mode=eff_mode,
                max_tokens=eff_max_tok,
                truncate_policy=eff_trunc,
                obs_tensors=obs_tensors,
                obs_keys=obs_keys,
                layer=layer,
                dtype=None if raw_single_mat is not None else dtype,
                as_torch=eff_as_torch,
                block_rows=block_rows,
                max_cached_blocks=max(8, math.ceil(shuffle_buffer_rows / block_rows) + 4),
            )
            if raw_single_mat is None and len(sscm_ds._shards) == 1 and isinstance(sscm_ds._shards[0], SSCMMatrix):
                raw_single_mat = sscm_ds._shards[0]
                cols_for_gpu = None
            else:
                cols_for_gpu = sscm_ds._col_sel

        if eff_as_torch:
            _ = _import_torch()
        if num_workers > 0 and not _has_torch():
            raise ImportError("`num_workers > 0` requires PyTorch (`pip install 'sscm-torch[torch]'`).")

        # Resolve distributed (`DDP`) `world_size` and `rank`
        if world_size is not None or rank is not None:
            eff_ws = 1 if world_size is None else int(world_size)
            eff_rk = 0 if rank is None else int(rank)
            if eff_ws < 1 or not (0 <= eff_rk < eff_ws):
                raise ValueError(f"Invalid distributed (rank={eff_rk}, world_size={eff_ws})")
        elif sampler is None and batch_sampler is None and _has_torch():
            torch = _import_torch()
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                eff_ws = int(torch.distributed.get_world_size())
                eff_rk = int(torch.distributed.get_rank())
            else:
                eff_ws, eff_rk = 1, 0
        else:
            eff_ws, eff_rk = 1, 0

        self.world_size = eff_ws
        self.rank = eff_rk

        # Resolve target device (`cuda`, `mps`, or `cpu`) & optional CUDA/emulator backend
        dev_id = 0
        if isinstance(device, int):
            dev_id = int(device)
            dev_str = f"cuda:{dev_id}"
        elif isinstance(device, str):
            dev_str = device.strip()
            if dev_str.startswith("cuda:"):
                dev_id = int(dev_str.split(":", 1)[1])
        elif device is not None and _has_torch() and isinstance(device, _import_torch().device):
            dev_str = str(device)
            if device.type == "cuda" and device.index is not None:
                dev_id = int(device.index)
        elif in_dev_mat is not None and in_dev_mat.backend.is_gpu:
            dev_id = in_dev_mat.backend.device_id
            dev_str = f"cuda:{dev_id}"
        else:
            if cuda_is_available():
                if eff_ws > 1 and _has_torch():
                    torch = _import_torch()
                    n_gpus = max(1, int(torch.cuda.device_count()))
                    dev_id = int(os.environ.get("LOCAL_RANK", eff_rk % n_gpus))
                dev_str = f"cuda:{dev_id}"
            else:
                dev_str = "cpu"

        self.device_str = dev_str
        self.device_id = dev_id
        self._is_mps = dev_str == "mps" or dev_str.startswith("mps:")
        is_cuda_str = dev_str == "cuda" or dev_str.startswith("cuda:")

        if self._is_mps and eff_mode == "csr" and eff_as_torch:
            raise NotImplementedError(
                "PyTorch MPS backend does not support sparse_csr_tensor; use mode='dense' or mode='tokens'"
            )

        if backend is not None:
            self._backend: CupyBackend | EmuBackend | None = get_backend(backend, device_id=dev_id)
        elif self._is_mps:
            self._backend = None
        elif in_dev_mat is not None:
            self._backend = in_dev_mat.backend
        elif residence != "cpu" and is_cuda_str:
            self._backend = get_backend("cupy", device_id=dev_id)
        else:
            self._backend = None

        # Resolve `residence` (raise immediately if user explicitly requested `vram` or `stream` without CUDA/emu)
        if residence in ("vram", "stream") and self._backend is None:
            raise RuntimeError(
                f"residence={residence!r} requires a CUDA GPU (or `backend='emu'`), but device={dev_str!r}."
            )

        if residence == "vram" and raw_single_mat is None:
            if len(sscm_ds._shards) == 1:
                sh0 = sscm_ds._shards[0]
                m_mem = sh0.to_memory() if isinstance(sh0, BackedSSCMMatrix) else sh0
                if sscm_ds._target_dtype is not None:
                    m_mem = m_mem.astype(sscm_ds._target_dtype)
                raw_single_mat = m_mem
                cols_for_gpu = None
            else:
                parts_m = [(s.to_memory() if isinstance(s, BackedSSCMMatrix) else s) for s in sscm_ds._shards]
                m_mem = sscm_vstack(parts_m)
                if sscm_ds._target_dtype is not None:
                    m_mem = m_mem.astype(sscm_ds._target_dtype)
                raw_single_mat = m_mem
                cols_for_gpu = None

        if residence == "auto":
            if self._backend is None:
                eff_res: Literal["vram", "stream", "cpu"] = "cpu"
            elif raw_single_mat is None:
                eff_res = (
                    "stream"
                    if (int(num_workers) == 0 and (eff_as_torch or device is not None or backend is not None))
                    else "cpu"
                )
            elif raw_single_mat.is_multi_pipeline:
                if int(num_workers) == 0 and (
                    in_dev_mat is not None or raw_single_mat.store.nbytes <= int(max_vram_store_bytes)
                ):
                    eff_res = "vram"
                else:
                    eff_res = "cpu"
            elif num_workers > 0:
                eff_res = "stream"
            elif in_dev_mat is not None or raw_single_mat.store.nbytes <= int(max_vram_store_bytes):
                eff_res = "vram"
            else:
                eff_res = "stream"
        else:
            eff_res = residence

        cpu_mat = raw_single_mat
        self._cols_h: np.ndarray | None = cols_for_gpu
        if cpu_mat is not None and self._cols_h is not None and eff_mode == "tokens":
            cpu_mat = cpu_mat[:, self._cols_h].copy()
            in_dev_mat = None
            self._cols_h = None

        if eff_res == "stream" and cpu_mat is not None:
            if cpu_mat.is_multi_pipeline:
                cpu_mat = None
            elif cpu_mat.has_index_view or (int(num_workers) > 0 and cpu_mat.store.tile_height > 1):
                cpu_mat = cpu_mat.copy(tile_height=1)

        self.residence = eff_res
        self.cpu_matrix: SSCMMatrix | None = cpu_mat
        self.n_obs = sscm_ds.n_obs
        self.n_vars = cpu_mat.shape[1] if cpu_mat is not None else sscm_ds.n_vars
        self.out_vars = len(self._cols_h) if self._cols_h is not None else sscm_ds.n_vars

        self.shuffle = eff_shuffle
        self.shuffle_mode: Literal["auto", "global", "block"] = shuffle_mode
        self.shuffle_buffer_rows = int(shuffle_buffer_rows)
        self.block_rows = int(block_rows)
        self.seed = int(seed)
        self._epoch = 0
        self.mode: Literal["dense", "csr", "tokens"] = eff_mode
        self.max_tokens = eff_max_tok
        self.truncate_policy: Literal["top_values", "first"] = eff_trunc
        self.as_torch = eff_as_torch
        self._sscm_dataset = sscm_ds
        self._has_custom_sampler = sampler is not None or batch_sampler is not None
        self._has_custom_batch_sampler = batch_sampler is not None
        self._has_user_collate = collate_fn is not None

        if self._has_custom_sampler:
            self.effective_shuffle_mode: Literal["none", "global", "block", "sampler"] = "sampler"
            resolved_shuf: Literal["global", "block"] = "global"
        elif not eff_shuffle:
            self.effective_shuffle_mode = "none"
            resolved_shuf = "block" if sscm_ds.is_backed else "global"
        elif shuffle_mode == "auto":
            resolved_shuf = "block" if sscm_ds.is_backed else "global"
            self.effective_shuffle_mode = resolved_shuf
        else:
            resolved_shuf = shuffle_mode
            self.effective_shuffle_mode = resolved_shuf
        self._resolved_shuffle_mode: Literal["global", "block"] = resolved_shuf

        self.dev_matrix: DeviceSSCMMatrix | None = None
        if eff_res == "vram":
            assert self._backend is not None and cpu_mat is not None
            self.dev_matrix = (
                in_dev_mat if in_dev_mat is not None else DeviceSSCMMatrix(cpu_mat, backend=self._backend)
            )

        self._stream_meta: StreamDecodeMeta | None = None
        if eff_res == "stream" and cpu_mat is not None:
            assert self._backend is not None
            self._stream_meta = build_stream_decode_meta(self._backend, cpu_mat.store)

        self.obs_tensors = sscm_ds.obs_tensors
        self._obs_dev: dict[str, Any] | None = None
        if self.obs_tensors is not None and self.as_torch and is_cuda_str and eff_res == "vram":
            torch = _import_torch()
            tdev = torch.device(self.device_str)
            self._obs_dev = {
                k: (v.to(tdev) if hasattr(v, "to") else torch.as_tensor(np.asarray(v), device=tdev))
                for k, v in self.obs_tensors.items()
            }

        self.last_epoch_stats = EpochLoaderStats(residence=eff_res)

        bs_for_sampler = eff_batch_size if eff_batch_size is not None else 1
        self._sscm_sampler: _SSCMSampler | None = None
        if not self._has_custom_sampler:
            self._sscm_sampler = _SSCMSampler(
                self.n_obs,
                batch_size=bs_for_sampler,
                shuffle=eff_shuffle,
                shuffle_mode=resolved_shuf,
                seed=self.seed,
                block_rows=self.block_rows,
                shuffle_buffer_rows=self.shuffle_buffer_rows,
                drop_last=bool(drop_last),
                rank=self.rank,
                world_size=self.world_size,
                num_workers=int(num_workers),
                worker_disjoint_blocks=(sscm_ds.is_backed and resolved_shuf == "block" and int(num_workers) > 1),
            )

        # PyTorch MPS does not support CUDA pinned host memory: never enable `pin_memory` on `"mps"`!
        eff_pin_memory = False if self._is_mps else bool(pin_memory)
        eff_pin_memory_device = "" if self._is_mps else pin_memory_device

        self._worker_emits_numpy = False
        if _has_torch():
            shm_ok = _torch_shm_available() if int(num_workers) > 0 else True
            if int(num_workers) > 0 and shm_ok:
                sscm_ds._share_memory_for_workers()
                if cpu_mat is not None:
                    _share_store_torch_memory(cpu_mat.store)

            worker_torch = self.as_torch and shm_ok
            self._worker_emits_numpy = self.as_torch and (not shm_ok) and (collate_fn is None)

            if int(num_workers) > 0 and eff_res == "stream":
                if cpu_mat is None:
                    raise ValueError(
                        "residence='stream' with num_workers > 0 requires a single-pipeline in-memory or .sscm mmap "
                        "SSCMMatrix; use residence='cpu' or num_workers=0 for multi-shard/backed containers."
                    )
                dl_dataset: Any = _StreamPacketDataset(
                    cpu_mat,
                    self.obs_tensors,
                    batch_size=bs_for_sampler,
                    as_torch=worker_torch,
                )
                eff_collate: Any = sscm_collate
            elif int(num_workers) > 0:
                dl_dataset = sscm_ds._clone_for_workers(
                    worker_safe_csr=(eff_mode == "csr" and worker_torch and collate_fn is None),
                    for_user_collate=(collate_fn is not None and eff_batch_size is not None),
                    worker_as_torch=(False if self._worker_emits_numpy else self.as_torch),
                )
                if collate_fn is not None:
                    eff_collate = collate_fn if shm_ok else _PipeSafeCollateWrapper(collate_fn)
                else:
                    eff_collate = sscm_collate
            else:
                dl_dataset = sscm_ds
                eff_collate = collate_fn if collate_fn is not None else sscm_collate

            eff_worker_init: Any = worker_init_fn
            if int(num_workers) > 0:
                tpw = max(1, usable_cpus() // int(num_workers))
                eff_worker_init = _SSCMWorkerInit(tpw, worker_init_fn)

            if batch_sampler is not None:
                super().__init__(
                    dl_dataset,
                    batch_size=1,
                    shuffle=False,
                    sampler=None,
                    batch_sampler=batch_sampler,
                    num_workers=int(num_workers),
                    collate_fn=eff_collate,
                    pin_memory=eff_pin_memory,
                    drop_last=False,
                    timeout=float(timeout),
                    worker_init_fn=eff_worker_init,
                    multiprocessing_context=multiprocessing_context,
                    generator=generator,
                    prefetch_factor=prefetch_factor,
                    persistent_workers=bool(persistent_workers),
                    pin_memory_device=eff_pin_memory_device,
                    in_order=bool(in_order),
                )
            else:
                super().__init__(
                    dl_dataset,
                    batch_size=eff_batch_size,
                    shuffle=False,
                    sampler=sampler if sampler is not None else self._sscm_sampler,
                    batch_sampler=None,
                    num_workers=int(num_workers),
                    collate_fn=eff_collate,
                    pin_memory=eff_pin_memory,
                    drop_last=bool(drop_last),
                    timeout=float(timeout),
                    worker_init_fn=eff_worker_init,
                    multiprocessing_context=multiprocessing_context,
                    generator=generator,
                    prefetch_factor=prefetch_factor,
                    persistent_workers=bool(persistent_workers),
                    pin_memory_device=eff_pin_memory_device,
                    in_order=bool(in_order),
                )
        else:
            self.dataset = sscm_ds
            self.batch_size = eff_batch_size
            self.num_workers = 0
            self.pin_memory = eff_pin_memory
            self.drop_last = bool(drop_last)
            self.sampler = sampler if sampler is not None else self._sscm_sampler
            self.batch_sampler = batch_sampler
            self.collate_fn = collate_fn

    def _is_cuda_target(self) -> bool:
        if not self.as_torch:
            return False
        if not (self.device_str == "cuda" or self.device_str.startswith("cuda:")):
            return False
        return bool(_import_torch().cuda.is_available())

    def _target_torch_device(self) -> Any:
        """Return target accelerator `torch.device` (`cuda` or `mps`) when `as_torch=True`, else `None`."""
        if not self.as_torch:
            return None
        torch = _import_torch()
        if self._is_mps:
            return torch.device(self.device_str)
        if (self.device_str == "cuda" or self.device_str.startswith("cuda:")) and bool(torch.cuda.is_available()):
            return torch.device(self.device_str)
        return None

    @property
    def epoch(self) -> int:
        """Next epoch index to be used by `__iter__` (controllable via `.set_epoch(epoch)`)."""
        return self._epoch

    def set_epoch(self, epoch: int) -> None:
        """Set the epoch index for deterministic per-epoch shuffling (including `DistributedSampler`)."""
        ep = int(epoch)
        self._epoch = ep
        if self._sscm_sampler is not None:
            self._sscm_sampler.set_epoch(ep)
        if self.sampler is not None and self.sampler is not self._sscm_sampler and hasattr(self.sampler, "set_epoch"):
            self.sampler.set_epoch(ep)

    def __len__(self) -> int:
        if _has_torch():
            return super().__len__()
        if self.batch_sampler is not None:
            return len(self.batch_sampler)
        n_samp = len(self.sampler) if self.sampler is not None else self.n_obs
        if self.batch_size is None:
            return n_samp
        if n_samp == 0:
            return 0
        if self.drop_last:
            return n_samp // self.batch_size
        return (n_samp + self.batch_size - 1) // self.batch_size

    def _batch_slices(self, cur_epoch: int) -> list[np.ndarray]:
        if self._has_custom_batch_sampler and self.batch_sampler is not None:
            out_bs: list[np.ndarray] = []
            for b in self.batch_sampler:
                arr = np.ascontiguousarray(list(b), dtype=np.int64)
                arr.setflags(write=False)
                out_bs.append(arr)
            return out_bs

        if self._has_custom_sampler and self.sampler is not None:
            raw_idx = np.fromiter(iter(self.sampler), dtype=np.int64)
            if self.batch_size is None:
                return [np.array([int(i)], dtype=np.int64) for i in raw_idx]
            B = int(self.batch_size)
            limit = (len(raw_idx) // B) * B if self.drop_last else len(raw_idx)
            out_s: list[np.ndarray] = []
            for i in range(0, limit, B):
                a = np.ascontiguousarray(raw_idx[i : min(i + B, len(raw_idx))])
                a.setflags(write=False)
                out_s.append(a)
            return out_s

        assert self._sscm_sampler is not None
        self._sscm_sampler.set_epoch(cur_epoch)
        order = self._sscm_sampler._epoch_array()
        if len(order) == 0:
            return []
        if self.batch_size is None:
            return [np.array([int(i)], dtype=np.int64) for i in order]
        B = int(self.batch_size)
        limit = (len(order) // B) * B if self.drop_last else len(order)
        batches: list[np.ndarray] = []
        for i in range(0, limit, B):
            a = np.ascontiguousarray(order[i : min(i + B, len(order))])
            a.setflags(write=False)
            batches.append(a)
        return batches

    def _wrap_output(self, raw_out: Any, nslot: int, *, non_blocking: bool = True) -> Any:
        if not self.as_torch:
            if self.mode == "tokens":
                if isinstance(raw_out, TokenBatch):
                    return raw_out
                ids, vals, lens = raw_out
                return TokenBatch(ids, vals, lens)
            return raw_out
        torch = _import_torch()
        if self._is_mps and self.mode == "csr":
            raise NotImplementedError(
                "PyTorch MPS backend does not support sparse_csr_tensor; use mode='dense' or mode='tokens'"
            )
        target_dev = self._target_torch_device()
        pin_cpu = bool(self.pin_memory) and target_dev is None

        if self.mode == "dense":
            return _cupy_or_np_to_torch(raw_out, device=target_dev, non_blocking=non_blocking, pin_cpu=pin_cpu)
        if self.mode == "csr":
            ip, ix, iv = raw_out
            if hasattr(ip, "dtype") and hasattr(ix, "dtype") and ip.dtype != ix.dtype:
                if getattr(ip, "shape", (0,))[0] > 0 and int(ip[-1]) < 0x7FFFFFFF:
                    ip = ip.astype(ix.dtype)
                else:
                    ix = ix.astype(ip.dtype)
            t_ip = _cupy_or_np_to_torch(ip, device=target_dev, non_blocking=non_blocking, pin_cpu=pin_cpu)
            t_ix = _cupy_or_np_to_torch(ix, device=target_dev, non_blocking=non_blocking, pin_cpu=pin_cpu)
            t_iv = _cupy_or_np_to_torch(iv, device=target_dev, non_blocking=non_blocking, pin_cpu=pin_cpu)
            return torch.sparse_csr_tensor(t_ip, t_ix, t_iv, size=(nslot, self.out_vars))
        ids, vals, lens = raw_out
        return TokenBatch(
            _cupy_or_np_to_torch(ids, device=target_dev, non_blocking=non_blocking, pin_cpu=pin_cpu),
            _cupy_or_np_to_torch(vals, device=target_dev, non_blocking=non_blocking, pin_cpu=pin_cpu),
            _cupy_or_np_to_torch(lens, device=target_dev, non_blocking=non_blocking, pin_cpu=pin_cpu),
        )

    def _gather_obs(self, rows: np.ndarray, *, stream: Any = None, slot: int | None = None) -> dict[str, Any] | None:
        if self.obs_tensors is None:
            return None
        if self._obs_dev is not None and self.as_torch:
            torch = _import_torch()
            tdev = torch.device(self.device_str)
            r_np = np.array(rows, copy=True) if not rows.flags.writeable else rows
            if stream is not None:
                with torch.cuda.stream(stream):
                    r_t = torch.from_numpy(r_np).to(tdev)
                    return {k: v.index_select(0, r_t) for k, v in self._obs_dev.items()}
            r_t = torch.from_numpy(r_np).to(tdev)
            return {k: v.index_select(0, r_t) for k, v in self._obs_dev.items()}

        out: dict[str, Any] = {}
        is_cuda = self._is_cuda_target()
        target_dev = self._target_torch_device()
        if is_cuda and slot is not None:
            torch = _import_torch()
            assert target_dev is not None
            pin_cache = getattr(self, "_obs_pin_slots", None)
            if pin_cache is None:
                pin_cache = [{}, {}]
                self._obs_pin_slots = pin_cache
            s_dict = pin_cache[slot % 2]
            B = len(rows)
            for k, v in self.obs_tensors.items():
                arr = np.ascontiguousarray(np.asarray(v)[rows])
                t_cpu = torch.from_numpy(arr.copy() if not arr.flags.writeable else arr)
                p_buf = s_dict.get(k)
                if (
                    p_buf is None
                    or p_buf.dtype != t_cpu.dtype
                    or p_buf.shape[0] < B
                    or p_buf.shape[1:] != t_cpu.shape[1:]
                ):
                    cap_b = max(B, int(self.batch_size or B))
                    p_buf = torch.empty((cap_b, *t_cpu.shape[1:]), dtype=t_cpu.dtype, pin_memory=True)
                    s_dict[k] = p_buf
                p_sl = p_buf[:B]
                p_sl.copy_(t_cpu, non_blocking=False)
                if stream is not None:
                    with torch.cuda.stream(stream):
                        out[k] = p_sl.to(target_dev, non_blocking=True)
                else:
                    out[k] = p_sl.to(target_dev, non_blocking=True)
            return out

        for k, v in self.obs_tensors.items():
            if hasattr(v, "index_select") and self.as_torch:
                torch = _import_torch()
                r_idx = torch.from_numpy(np.array(rows, copy=True)).to(v.device)
                sel = v.index_select(0, r_idx)
                if target_dev is not None and not _same_torch_device(sel.device, target_dev):
                    sel = sel.to(target_dev, non_blocking=is_cuda)
                out[k] = sel
            else:
                arr = np.asarray(v)[rows]
                if self.as_torch:
                    out[k] = _cupy_or_np_to_torch(
                        arr,
                        device=target_dev,
                        non_blocking=is_cuda,
                        pin_cpu=bool(self.pin_memory) and target_dev is None,
                    )
                else:
                    out[k] = arr
        return out

    def _finalize_item(self, x_out: Any, obs_out: dict[str, Any] | None) -> Any:
        return x_out if obs_out is None else (x_out, obs_out)

    def __iter__(self) -> Iterator[Any]:  # type: ignore[override]
        cur_epoch = self._epoch
        self._epoch = cur_epoch + 1
        if self._sscm_sampler is not None:
            self._sscm_sampler.set_epoch(cur_epoch)

        stats = EpochLoaderStats(residence=self.residence)
        self.last_epoch_stats = stats

        if self.num_workers > 0:
            if self.residence == "stream":
                return self._iter_multiprocess_stream(stats)
            return self._iter_multiprocess_cpu(stats)

        if self.batch_size is None and not self._has_custom_sampler:
            return self._iter_single_unbatched(cur_epoch, stats)
        if self._has_user_collate and self.collate_fn is not None:
            return self._iter_custom_collate_single(cur_epoch, stats)

        if (
            self._sscm_dataset.is_backed
            and not self._has_custom_sampler
            and self.batch_size is not None
            and (not self.shuffle or self._resolved_shuffle_mode == "block")
        ):
            return self._iter_backed_reservoir(cur_epoch, stats)

        batches = self._batch_slices(cur_epoch)
        if not batches:
            return iter(())

        if self.residence == "vram":
            return self._iter_vram(batches, stats)
        if self.residence == "stream":
            return self._iter_stream(batches, stats)
        return self._iter_cpu(batches, stats)

    def _iter_single_unbatched(self, cur_epoch: int, stats: EpochLoaderStats) -> Iterator[Any]:
        assert self._sscm_sampler is not None
        self._sscm_sampler.set_epoch(cur_epoch)
        has_target = self.collate_fn is None and self._target_torch_device() is not None
        for idx in self._sscm_sampler._epoch_array():
            item = self._sscm_dataset[int(idx)]
            if self.collate_fn is not None:
                item = self.collate_fn(item)
                stats.batches += 1
                stats.cells += 1
                yield item
            elif has_target:
                moved = self._move_worker_item_to_target(item, stats)
                # Ensure unbatched single item counts as 1 cell even for 1D `[G]` dense vectors
                stats.cells = stats.batches
                yield moved
            else:
                stats.batches += 1
                stats.cells += 1
                yield item

    def _iter_custom_collate_single(self, cur_epoch: int, stats: EpochLoaderStats) -> Iterator[Any]:
        batches = self._batch_slices(cur_epoch)
        assert self.collate_fn is not None
        for rows in batches:
            samples = [self._sscm_dataset[int(i)] for i in rows]
            out = self.collate_fn(samples)
            stats.batches += 1
            stats.cells += len(rows)
            yield out

    def _move_worker_item_to_target(self, item: Any, stats: EpochLoaderStats) -> Any:
        torch = _import_torch()
        tdev = self._target_torch_device()
        nb_flag = tdev is not None and tdev.type == "cuda"

        def _count_and_transfer_x(x: Any) -> tuple[Any, int, int]:
            if isinstance(x, _RawCSRBatch):
                c = int(x.shape[0])
                if tdev is not None:
                    if self._is_mps:
                        raise NotImplementedError(
                            "PyTorch MPS backend does not support sparse_csr_tensor; use mode='dense' or mode='tokens'"
                        )
                    ip_d = x.crow_indices.to(tdev, non_blocking=nb_flag)
                    ix_d = x.col_indices.to(tdev, non_blocking=nb_flag)
                    iv_d = x.values.to(tdev, non_blocking=nb_flag)
                    nb = int(ip_d.nbytes + ix_d.nbytes + iv_d.nbytes)
                    return torch.sparse_csr_tensor(ip_d, ix_d, iv_d, size=x.shape), c, nb
                return torch.sparse_csr_tensor(x.crow_indices, x.col_indices, x.values, size=x.shape), c, 0
            if isinstance(x, TokenBatch):
                c = int(x.lengths.shape[0]) if getattr(x.lengths, "ndim", 0) >= 1 else 1
                if self._worker_emits_numpy and not isinstance(x.col_ids, torch.Tensor):
                    ids_t = _cupy_or_np_to_torch(x.col_ids, device=tdev, non_blocking=nb_flag)
                    vals_t = _cupy_or_np_to_torch(x.values, device=tdev, non_blocking=nb_flag)
                    lens_t = _cupy_or_np_to_torch(x.lengths, device=tdev, non_blocking=nb_flag)
                    nb = int(ids_t.nbytes + vals_t.nbytes + lens_t.nbytes) if tdev is not None else 0
                    return TokenBatch(ids_t, vals_t, lens_t), c, nb
                if tdev is not None:
                    ids_d = x.col_ids.to(tdev, non_blocking=nb_flag)
                    vals_d = x.values.to(tdev, non_blocking=nb_flag)
                    lens_d = x.lengths.to(tdev, non_blocking=nb_flag)
                    nb = int(ids_d.nbytes + vals_d.nbytes + lens_d.nbytes)
                    return TokenBatch(ids_d, vals_d, lens_d), c, nb
                return x, c, 0
            if isinstance(x, torch.Tensor):
                c = int(x.shape[0]) if x.ndim >= 1 else 1
                if tdev is not None:
                    if x.layout == torch.sparse_csr:
                        if self._is_mps:
                            raise NotImplementedError(
                                "PyTorch MPS backend does not support sparse_csr_tensor; "
                                "use mode='dense' or mode='tokens'"
                            )
                        ip_d = x.crow_indices().to(tdev, non_blocking=nb_flag)
                        ix_d = x.col_indices().to(tdev, non_blocking=nb_flag)
                        iv_d = x.values().to(tdev, non_blocking=nb_flag)
                        nb = int(ip_d.nbytes + ix_d.nbytes + iv_d.nbytes)
                        return torch.sparse_csr_tensor(ip_d, ix_d, iv_d, size=x.shape), c, nb
                    x_d = x.to(tdev, non_blocking=nb_flag)
                    return x_d, c, int(x_d.nbytes)
                return x, c, 0
            if isinstance(x, np.ndarray):
                c = int(x.shape[0]) if x.ndim >= 1 else 1
                if self._worker_emits_numpy:
                    x_t = _cupy_or_np_to_torch(x, device=tdev, non_blocking=nb_flag)
                    return x_t, c, (int(x_t.nbytes) if tdev is not None else 0)
                return x, c, 0
            if isinstance(x, tuple) and len(x) == 3 and isinstance(x[0], np.ndarray):
                c = max(0, len(x[0]) - 1)
                if self._worker_emits_numpy:
                    if self._is_mps:
                        raise NotImplementedError(
                            "PyTorch MPS backend does not support sparse_csr_tensor; use mode='dense' or mode='tokens'"
                        )
                    ip_t = _cupy_or_np_to_torch(x[0], device=tdev, non_blocking=nb_flag)
                    ix_t = _cupy_or_np_to_torch(x[1], device=tdev, non_blocking=nb_flag)
                    iv_t = _cupy_or_np_to_torch(x[2], device=tdev, non_blocking=nb_flag)
                    nb = int(ip_t.nbytes + ix_t.nbytes + iv_t.nbytes) if tdev is not None else 0
                    return torch.sparse_csr_tensor(ip_t, ix_t, iv_t, size=(c, self.out_vars)), c, nb
                return x, c, 0
            return x, (len(x) if hasattr(x, "__len__") else 0), 0

        if not self._has_user_collate and self.obs_tensors is not None and isinstance(item, tuple) and len(item) == 2:
            x_part, obs_part = item
            x_moved, cells_b, h2d_b = _count_and_transfer_x(x_part)
            if isinstance(obs_part, Mapping):
                if self._worker_emits_numpy:
                    obs_moved = {
                        k: (
                            _cupy_or_np_to_torch(v, device=tdev, non_blocking=nb_flag)
                            if not isinstance(v, torch.Tensor)
                            else (v.to(tdev, non_blocking=nb_flag) if tdev is not None else v)
                        )
                        for k, v in obs_part.items()
                    }
                elif tdev is not None:
                    obs_moved = {
                        k: (v.to(tdev, non_blocking=nb_flag) if isinstance(v, torch.Tensor) else v)
                        for k, v in obs_part.items()
                    }
                else:
                    obs_moved = obs_part
            else:
                obs_moved = obs_part
            stats.batches += 1
            stats.cells += cells_b
            stats.h2d_payload_bytes += h2d_b
            return x_moved, obs_moved

        x_moved, cells_b, h2d_b = _count_and_transfer_x(item)
        stats.batches += 1
        stats.cells += cells_b
        stats.h2d_payload_bytes += h2d_b
        return x_moved

    def _iter_multiprocess_cpu(self, stats: EpochLoaderStats) -> Iterator[Any]:
        for raw_batch in super().__iter__():
            if self._has_user_collate:
                raw_batch = _unbox_tensors_from_pipe(raw_batch)
            yield self._move_worker_item_to_target(raw_batch, stats)

    def _iter_multiprocess_stream(self, stats: EpochLoaderStats) -> Iterator[Any]:
        """Consume compact compressed `_PackedStreamPacket`s from `num_workers` CPU workers and decode on GPU warps!"""
        assert self._backend is not None and self._stream_meta is not None and self.cpu_matrix is not None
        meta = self._stream_meta
        use_cuda_gpu = self._backend.is_gpu and self._is_cuda_target()
        target_dev = self._target_torch_device()

        if not use_cuda_gpu:
            for pkt in super().__iter__():
                assert isinstance(pkt, _PackedStreamPacket)
                pay_np = pkt.payload_u8.numpy() if hasattr(pkt.payload_u8, "numpy") else np.asarray(pkt.payload_u8)
                rbo_np = (
                    pkt.rbo_u64.numpy().view(np.uint64)
                    if hasattr(pkt.rbo_u64, "numpy")
                    else np.asarray(pkt.rbo_u64, dtype=np.uint64)
                )
                rnnz_np = (
                    pkt.rnnz_u32.numpy().view(np.uint32)
                    if hasattr(pkt.rnnz_u32, "numpy")
                    else np.asarray(pkt.rnnz_u32, dtype=np.uint32)
                )
                rows_np = pkt.rows_i64.numpy() if hasattr(pkt.rows_i64, "numpy") else np.asarray(pkt.rows_i64)
                B = len(rows_np)
                nbytes = int(pkt.nbytes)
                stats.h2d_payload_bytes += nbytes + rbo_np.nbytes + rnnz_np.nbytes
                stats.batches += 1
                stats.cells += B

                W_d = self._backend.asarray(pay_np[:nbytes].view(np.uint64))
                rbo_d = self._backend.asarray(rbo_np)
                rnnz_d = self._backend.asarray(rnnz_np)
                raw = _call_decode_packed_batch(
                    meta,
                    W_batch=W_d,
                    nwords=nbytes // 8,
                    rbo_batch=rbo_d,
                    row_nnz_batch=rnnz_d,
                    nslot=B,
                    mode=self.mode,
                    pipe=self.cpu_matrix.pipeline,
                    batch_rows_h=rows_np,
                    cols_h=self._cols_h,
                    max_tokens=self.max_tokens,
                    truncate_policy=self.truncate_policy,
                    dtype=self.cpu_matrix.dtype,
                    stream=None,
                    check_errors=True,
                )
                x_out = self._wrap_output(raw, B)
                obs_out = (
                    {
                        k: (_cupy_or_np_to_torch(v, device=target_dev) if self.as_torch else v)
                        for k, v in pkt.obs_batch.items()
                    }
                    if pkt.obs_batch is not None
                    else None
                )
                yield self._finalize_item(x_out, obs_out)
            return

        assert isinstance(self._backend, CupyBackend)
        torch = _import_torch()
        cp = self._backend.cp
        tdev = torch.device(self.device_str)
        prefetch_stream = torch.cuda.Stream(device=tdev)
        async_ok = self.mode == "dense" or (self.mode == "tokens" and self.max_tokens is not None)

        for pkt in super().__iter__():
            assert isinstance(pkt, _PackedStreamPacket)
            rows_np = pkt.rows_i64.numpy()
            rbo_np = pkt.rbo_u64.numpy().view(np.uint64)
            rnnz_np = pkt.rnnz_u32.numpy().view(np.uint32)
            B = len(rows_np)
            nbytes = int(pkt.nbytes)
            stats.h2d_payload_bytes += nbytes + rbo_np.nbytes + rnnz_np.nbytes
            stats.batches += 1
            stats.cells += B

            if async_ok:
                with torch.cuda.stream(prefetch_stream), self._backend.stream_context(prefetch_stream):
                    g_pay = pkt.payload_u8[:nbytes].to(tdev, non_blocking=True)
                    W_d = cp.from_dlpack(g_pay).view(cp.uint64)
                    rbo_d = cp.asarray(rbo_np)
                    rnnz_d = cp.asarray(rnnz_np)
                    raw = _call_decode_packed_batch(
                        meta,
                        W_batch=W_d,
                        nwords=nbytes // 8,
                        rbo_batch=rbo_d,
                        row_nnz_batch=rnnz_d,
                        nslot=B,
                        mode=self.mode,
                        pipe=self.cpu_matrix.pipeline,
                        batch_rows_h=rows_np,
                        cols_h=self._cols_h,
                        max_tokens=self.max_tokens,
                        truncate_policy=self.truncate_policy,
                        dtype=self.cpu_matrix.dtype,
                        stream=prefetch_stream,
                        check_errors=False,
                    )
                    x_out = self._wrap_output(raw, B)
                    obs_out = (
                        {k: v.to(tdev, non_blocking=True) for k, v in pkt.obs_batch.items()}
                        if pkt.obs_batch is not None
                        else None
                    )
                torch.cuda.current_stream(tdev).wait_stream(prefetch_stream)
                yield self._finalize_item(x_out, obs_out)
            else:
                g_pay = pkt.payload_u8[:nbytes].to(tdev, non_blocking=False)
                with cp.cuda.Device(self.device_id):
                    W_d = cp.from_dlpack(g_pay).view(cp.uint64)
                    rbo_d = cp.asarray(rbo_np)
                    rnnz_d = cp.asarray(rnnz_np)
                raw = _call_decode_packed_batch(
                    meta,
                    W_batch=W_d,
                    nwords=nbytes // 8,
                    rbo_batch=rbo_d,
                    row_nnz_batch=rnnz_d,
                    nslot=B,
                    mode=self.mode,
                    pipe=self.cpu_matrix.pipeline,
                    batch_rows_h=rows_np,
                    cols_h=self._cols_h,
                    max_tokens=self.max_tokens,
                    truncate_policy=self.truncate_policy,
                    dtype=self.cpu_matrix.dtype,
                    stream=None,
                    check_errors=True,
                )
                x_out = self._wrap_output(raw, B)
                obs_out = (
                    {k: v.to(tdev, non_blocking=True) for k, v in pkt.obs_batch.items()}
                    if pkt.obs_batch is not None
                    else None
                )
                yield self._finalize_item(x_out, obs_out)

    # ------------------------------------------------------------------
    # Disk-Streaming Backed Compressed Rolling Half-Buffer Reservoir (`num_workers == 0`)
    # ------------------------------------------------------------------

    def _make_cuda_stream_runner(self, bs_cap: int, init_cap: int = 1 << 20) -> _CudaPinnedStreamRunner | None:
        if not (self.residence == "stream" and isinstance(self._backend, CupyBackend) and self._is_cuda_target()):
            return None
        return _CudaPinnedStreamRunner(
            self._backend,
            self.device_str,
            self.device_id,
            bs_cap=bs_cap,
            init_cap=init_cap,
        )

    def _decode_from_window_matrix(
        self,
        win_mat: SSCMMatrix,
        local_sl: np.ndarray,
        global_rows: np.ndarray,
        stats: EpochLoaderStats,
        *,
        win_stream_meta: StreamDecodeMeta | None = None,
    ) -> Any:
        B = len(local_sl)
        sub = win_mat.take_rows(local_sl)
        count_h2d = self.device_str.startswith("cuda") or (self.as_torch and self._is_mps)

        if self.residence == "stream" and not win_mat.is_multi_pipeline and not sub.is_multi_pipeline:
            assert self._backend is not None
            comp_win = sub.copy(tile_height=1) if win_mat.has_index_view else win_mat
            eff_rows = np.arange(B, dtype=np.int64) if comp_win is not win_mat else local_sl
            meta = (
                win_stream_meta
                if (win_stream_meta is not None and comp_win is win_mat)
                else build_stream_decode_meta(self._backend, comp_win.store)
            )
            host_buf, nbytes, rbo_h, rnnz_h = _pack_store_records_host(comp_win.store, eff_rows)
            stats.h2d_payload_bytes += nbytes + rbo_h.nbytes + rnnz_h.nbytes
            W_d = self._backend.asarray(host_buf[:nbytes].view(np.uint64))
            rbo_d = self._backend.asarray(rbo_h)
            rnnz_d = self._backend.asarray(rnnz_h)
            raw = _call_decode_packed_batch(
                meta,
                W_batch=W_d,
                nwords=nbytes // 8,
                rbo_batch=rbo_d,
                row_nnz_batch=rnnz_d,
                nslot=B,
                mode=self.mode,
                pipe=comp_win.pipeline,
                batch_rows_h=eff_rows,
                cols_h=None,
                max_tokens=self.max_tokens,
                truncate_policy=self.truncate_policy,
                dtype=comp_win.dtype,
                stream=None,
                check_errors=True,
            )
        elif self.mode == "dense":
            arr = sub.toarray()
            if count_h2d:
                stats.h2d_payload_bytes += arr.nbytes
            raw = arr
        elif self.mode == "csr":
            ip, ix, iv = sub.tocsr_arrays(indptr_int64=False)
            idx_dt = np.int64 if (ip.dtype == np.int64 or ix.dtype == np.int64) else np.int32
            ip = np.ascontiguousarray(ip, dtype=idx_dt)
            ix = np.ascontiguousarray(ix, dtype=idx_dt)
            iv = np.ascontiguousarray(iv)
            if count_h2d:
                stats.h2d_payload_bytes += ip.nbytes + ix.nbytes + iv.nbytes
            raw = (ip, ix, iv)
        else:
            tb = sub.pack_tokens(max_tokens=self.max_tokens, truncate_policy=self.truncate_policy)
            if count_h2d:
                stats.h2d_payload_bytes += tb.col_ids.nbytes + tb.values.nbytes + tb.lengths.nbytes
            raw = tb

        stats.batches += 1
        stats.cells += B
        x_out = self._wrap_output(raw, B)
        obs_out = self._gather_obs(global_rows)
        return self._finalize_item(x_out, obs_out)

    def _emit_window_batches(
        self,
        win_mat: SSCMMatrix,
        local_batches: list[np.ndarray],
        global_batches: list[np.ndarray],
        stats: EpochLoaderStats,
        gpu_runner: _CudaPinnedStreamRunner | None,
    ) -> Iterator[Any]:
        if not local_batches:
            return
        async_ok = self.mode == "dense" or (self.mode == "tokens" and self.max_tokens is not None)
        if (
            gpu_runner is not None
            and async_ok
            and not win_mat.has_index_view
            and not win_mat.is_multi_pipeline
            and len(local_batches) > 1
        ):
            assert self._backend is not None
            meta = build_stream_decode_meta(self._backend, win_mat.store)
            yield from gpu_runner.iter_batches(
                self,
                win_mat,
                meta,
                local_batches,
                global_batches,
                cols_h=None,
                stats=stats,
            )
            return

        w_smeta = (
            build_stream_decode_meta(self._backend, win_mat.store)
            if (
                self.residence == "stream"
                and self._backend is not None
                and not win_mat.is_multi_pipeline
                and not win_mat.has_index_view
            )
            else None
        )
        for loc_sl, glb_sl in zip(local_batches, global_batches, strict=True):
            yield self._decode_from_window_matrix(win_mat, loc_sl, glb_sl, stats, win_stream_meta=w_smeta)

    def _load_backed_window(self, global_rows: np.ndarray) -> SSCMMatrix:
        """Load a forward-sorted multi-block window across 1 or more shards without touching block LRU cache."""
        ds = self._sscm_dataset
        if len(global_rows) == 0:
            return ds._fetch_submatrix(global_rows)

        if len(ds._shards) == 1:
            sh0 = ds._shards[0]
            sub0 = sh0.take_rows(global_rows) if isinstance(sh0, SSCMMatrix) else sh0[global_rows].to_memory()
            return sub0.astype(ds._target_dtype) if ds._target_dtype is not None else sub0

        shard_ids = np.searchsorted(ds._shard_offsets[1:], global_rows, side="right")
        u_shards = np.unique(shard_ids)
        parts: list[SSCMMatrix] = []
        order_positions: list[np.ndarray] = []
        for sid_v in u_shards:
            sid = int(sid_v)
            pos = np.flatnonzero(shard_ids == sid)
            loc = np.ascontiguousarray(global_rows[pos] - ds._shard_offsets[sid], dtype=np.int64)
            loc.setflags(write=False)
            sh = ds._shards[sid]
            sub_m = sh.take_rows(loc) if isinstance(sh, SSCMMatrix) else sh[loc].to_memory()
            if ds._target_dtype is not None:
                sub_m = sub_m.astype(ds._target_dtype)
            parts.append(sub_m)
            order_positions.append(pos)

        stacked = parts[0] if len(parts) == 1 else sscm_vstack(parts)
        if len(parts) == 1:
            return stacked
        inv = np.empty(len(global_rows), dtype=np.int64)
        cur = 0
        for pos in order_positions:
            ln = len(pos)
            inv[pos] = np.arange(cur, cur + ln, dtype=np.int64)
            cur += ln
        inv.setflags(write=False)
        return stacked.take_rows(inv)

    def _iter_backed_reservoir(self, cur_epoch: int, stats: EpochLoaderStats) -> Iterator[Any]:
        """Stream disk-backed containers via forward-sorted block reads + compressed rolling reservoir."""
        assert self.batch_size is not None
        B = int(self.batch_size)
        if self.n_obs == 0:
            return
        if self.drop_last and self.n_obs < self.world_size * B:
            return

        blk_r = self.block_rows
        eff_buf = max(2 * B, self.shuffle_buffer_rows)
        gpu_runner = self._make_cuda_stream_runner(B)

        if not self.shuffle:
            seq_rows = _build_epoch_row_order(
                self.n_obs,
                batch_size=B,
                shuffle=False,
                shuffle_mode="block",
                seed=self.seed,
                epoch=cur_epoch,
                block_rows=blk_r,
                shuffle_buffer_rows=eff_buf,
                drop_last=self.drop_last,
                rank=self.rank,
                world_size=self.world_size,
            )
            if len(seq_rows) == 0:
                return
            win_step = max(B, (eff_buf // B) * B)
            win_slices = [seq_rows[i : i + win_step] for i in range(0, len(seq_rows), win_step)]
            for w_arr in win_slices:
                w_arr.setflags(write=False)

            with ThreadPoolExecutor(max_workers=1) as pool:
                fut: Future[SSCMMatrix] = pool.submit(self._load_backed_window, win_slices[0])
                for wi, w_rows in enumerate(win_slices):
                    w_mat = fut.result()
                    nxt_fut = (
                        pool.submit(self._load_backed_window, win_slices[wi + 1])
                        if wi + 1 < len(win_slices)
                        else None
                    )
                    m_len = w_mat.shape[0]
                    loc_bs: list[np.ndarray] = []
                    glb_bs: list[np.ndarray] = []
                    for pos in range(0, m_len, B):
                        end_p = min(pos + B, m_len)
                        sl = np.arange(pos, end_p, dtype=np.int64)
                        sl.setflags(write=False)
                        loc_bs.append(sl)
                        glb_bs.append(w_rows[pos:end_p])
                    yield from self._emit_window_batches(w_mat, loc_bs, glb_bs, stats, gpu_runner)
                    if nxt_fut is not None:
                        fut = nxt_fut
            return

        # `shuffle=True, shuffle_mode="block"` disk-streaming Compressed Rolling Half-Buffer Reservoir
        n_blocks = (self.n_obs + blk_r - 1) // blk_r
        base_rng = _make_epoch_rng(self.seed, cur_epoch)
        blk_perm = base_rng.permutation(n_blocks)

        if self.world_size > 1:
            rank_order = _build_epoch_row_order(
                self.n_obs,
                batch_size=B,
                shuffle=True,
                shuffle_mode="block",
                seed=self.seed,
                epoch=cur_epoch,
                block_rows=blk_r,
                shuffle_buffer_rows=eff_buf,
                drop_last=self.drop_last,
                rank=self.rank,
                world_size=self.world_size,
            )
            if len(rank_order) == 0:
                return
            win_step = max(B, (eff_buf // B) * B)
            for w0 in range(0, len(rank_order), win_step):
                w_sub = rank_order[w0 : w0 + win_step]
                u_rows, inv_u = np.unique(w_sub, return_inverse=True)
                u_rows.setflags(write=False)
                u_mat = self._load_backed_window(u_rows)
                loc_bs = []
                glb_bs = []
                for pos in range(0, len(w_sub), B):
                    end_p = min(pos + B, len(w_sub))
                    loc_sl = np.ascontiguousarray(inv_u[pos:end_p], dtype=np.int64)
                    loc_sl.setflags(write=False)
                    loc_bs.append(loc_sl)
                    glb_bs.append(w_sub[pos:end_p])
                yield from self._emit_window_batches(u_mat, loc_bs, glb_bs, stats, gpu_runner)
            return

        # Single-rank (`world_size == 1`) exact rolling half-buffer compressed reservoir with background prefetch!
        half_rows = max(B, (eff_buf // (2 * B)) * B)
        init_blks = max(1, math.ceil(eff_buf / blk_r))
        step_blks = max(1, math.ceil(half_rows / blk_r))

        groups: list[np.ndarray] = []
        b_cur = 0
        first_b = np.sort(blk_perm[:init_blks])
        r0_arr = np.concatenate(
            [np.arange(int(b) * blk_r, min((int(b) + 1) * blk_r, self.n_obs), dtype=np.int64) for b in first_b]
        )
        r0_arr.setflags(write=False)
        groups.append(r0_arr)
        b_cur += len(first_b)

        while b_cur < n_blocks:
            sub_b = np.sort(blk_perm[b_cur : b_cur + step_blks])
            r_sub = np.concatenate(
                [np.arange(int(b) * blk_r, min((int(b) + 1) * blk_r, self.n_obs), dtype=np.int64) for b in sub_b]
            )
            r_sub.setflags(write=False)
            groups.append(r_sub)
            b_cur += len(sub_b)

        target_cells = (self.n_obs // B) * B if self.drop_last else self.n_obs
        emitted_cells = 0

        with ThreadPoolExecutor(max_workers=1) as pool:
            fut0 = pool.submit(self._load_backed_window, groups[0])
            buf_mat = fut0.result()
            buf_rows = groups[0]
            next_gi = 1
            next_fut = pool.submit(self._load_backed_window, groups[next_gi]) if next_gi < len(groups) else None

            while emitted_cells < target_cells:
                m_cur = buf_mat.shape[0]
                perm = base_rng.permutation(m_cur)

                if next_gi < len(groups):
                    n_emit_batches = max(1, (m_cur // 2) // B)
                    emit_end = min(n_emit_batches * B, (m_cur // B) * B, target_cells - emitted_cells)
                    loc_bs = []
                    glb_bs = []
                    for pos in range(0, emit_end, B):
                        end_p = min(pos + B, emit_end)
                        sl = np.ascontiguousarray(perm[pos:end_p], dtype=np.int64)
                        sl.setflags(write=False)
                        loc_bs.append(sl)
                        glb_bs.append(buf_rows[sl])
                        emitted_cells += len(sl)
                        if emitted_cells >= target_cells:
                            break
                    yield from self._emit_window_batches(buf_mat, loc_bs, glb_bs, stats, gpu_runner)

                    if emitted_cells >= target_cells:
                        if next_fut is not None:
                            next_fut.cancel()
                        break

                    rem_sl = np.ascontiguousarray(perm[emit_end:], dtype=np.int64)
                    rem_sl.setflags(write=False)
                    assert next_fut is not None
                    inc_mat = next_fut.result()
                    inc_rows = groups[next_gi]
                    next_gi += 1
                    next_fut = (
                        pool.submit(self._load_backed_window, groups[next_gi])
                        if next_gi < len(groups)
                        else None
                    )
                    if len(rem_sl) > 0:
                        surv_mat = buf_mat.take_rows(rem_sl)
                        buf_mat = sscm_vstack([surv_mat, inc_mat])
                        buf_rows = np.concatenate([buf_rows[rem_sl], inc_rows])
                    else:
                        buf_mat = inc_mat
                        buf_rows = inc_rows
                else:
                    rem_allow = min(m_cur, target_cells - emitted_cells)
                    if self.drop_last:
                        rem_allow = (rem_allow // B) * B
                    loc_bs = []
                    glb_bs = []
                    for pos in range(0, rem_allow, B):
                        end_p = min(pos + B, rem_allow)
                        sl = np.ascontiguousarray(perm[pos:end_p], dtype=np.int64)
                        sl.setflags(write=False)
                        loc_bs.append(sl)
                        glb_bs.append(buf_rows[sl])
                        emitted_cells += len(sl)
                    yield from self._emit_window_batches(buf_mat, loc_bs, glb_bs, stats, gpu_runner)
                    break

    # ------------------------------------------------------------------
    # Single-Process Fast Paths (`vram`, `stream`, `cpu` with `num_workers == 0`)
    # ------------------------------------------------------------------

    def _decode_vram_one(self, rows: np.ndarray, *, stream: Any = None) -> tuple[Any, dict[str, Any] | None]:
        assert self.dev_matrix is not None
        check_err = stream is None
        if self.mode == "dense":
            raw = self.dev_matrix.read_dense(rows, cols=self._cols_h, stream=stream, check_errors=check_err)
        elif self.mode == "csr":
            raw = self.dev_matrix.read_csr(rows, cols=self._cols_h, stream=stream, check_errors=check_err)
        else:
            raw = self.dev_matrix.read_tokens(
                rows,
                max_tokens=self.max_tokens,
                truncate_policy=self.truncate_policy,
                stream=stream,
                check_errors=check_err,
            )
        x_out = self._wrap_output(raw, len(rows))
        obs_out = self._gather_obs(rows, stream=stream)
        return x_out, obs_out

    def _iter_vram(self, batches: list[np.ndarray], stats: EpochLoaderStats) -> Iterator[Any]:
        assert self._backend is not None
        use_cuda_prefetch = (
            self._backend.is_gpu
            and self._is_cuda_target()
            and self.mode == "dense"
            and len(batches) > 1
        )
        if not use_cuda_prefetch:
            for rows in batches:
                x_out, obs_out = self._decode_vram_one(rows, stream=None)
                stats.batches += 1
                stats.cells += len(rows)
                yield self._finalize_item(x_out, obs_out)
            return

        torch = _import_torch()
        tdev = torch.device(self.device_str)
        prefetch_stream = torch.cuda.Stream(device=tdev)
        slot_main_ev = [torch.cuda.Event(), torch.cuda.Event()]
        slot_hold: list[Any] = [None, None]

        try:
            with torch.cuda.stream(prefetch_stream), self._backend.stream_context(prefetch_stream):
                next_pair = self._decode_vram_one(batches[0], stream=prefetch_stream)

            for idx in range(len(batches)):
                main_stream = torch.cuda.current_stream(tdev)
                main_stream.wait_stream(prefetch_stream)
                cur_x, cur_obs = next_pair
                cur_slot = idx % 2
                rows_cur = batches[idx]
                stats.batches += 1
                stats.cells += len(rows_cur)

                if idx + 1 < len(batches):
                    nxt_slot = (idx + 1) % 2
                    if idx + 1 >= 2:
                        prefetch_stream.wait_event(slot_main_ev[nxt_slot])
                        slot_hold[nxt_slot] = None
                    with torch.cuda.stream(prefetch_stream), self._backend.stream_context(prefetch_stream):
                        next_pair = self._decode_vram_one(batches[idx + 1], stream=prefetch_stream)

                slot_hold[cur_slot] = (cur_x, cur_obs)
                yield self._finalize_item(cur_x, cur_obs)
                slot_main_ev[cur_slot].record(torch.cuda.current_stream(tdev))
        finally:
            prefetch_stream.synchronize()
            slot_hold[0] = None
            slot_hold[1] = None

    def _iter_stream(self, batches: list[np.ndarray], stats: EpochLoaderStats) -> Iterator[Any]:
        """Double-buffered pinned-host compressed record gather -> async H2D -> on-GPU warp decode!"""
        if self.cpu_matrix is None:
            for rows in batches:
                sub_m = self._sscm_dataset._fetch_submatrix(rows).copy(tile_height=1)
                id_sl = np.arange(len(rows), dtype=np.int64)
                id_sl.setflags(write=False)
                yield self._decode_from_window_matrix(sub_m, id_sl, rows, stats)
            return

        assert self._backend is not None and self._stream_meta is not None
        st = self.cpu_matrix.store
        meta = self._stream_meta
        bs_cap = max((len(r) for r in batches), default=1)
        avg_row_bytes = max(64, int(st.payload_bytes / max(st.n_rows, 1)))
        init_cap = max(65536, int(bs_cap * avg_row_bytes * 2) + 1024)

        gpu_runner = self._make_cuda_stream_runner(bs_cap, init_cap=init_cap)
        if gpu_runner is not None:
            yield from gpu_runner.iter_batches(
                self,
                self.cpu_matrix,
                meta,
                batches,
                batches,
                cols_h=self._cols_h,
                stats=stats,
            )
            return

        host_buf: np.ndarray | None = np.empty(init_cap, dtype=np.uint8)
        for rows in batches:
            B = len(rows)
            host_buf, nbytes, rbo_h, rnnz_h = _pack_store_records_host(st, rows, host_buf)
            stats.h2d_payload_bytes += nbytes + rbo_h.nbytes + rnnz_h.nbytes
            stats.batches += 1
            stats.cells += B

            W_d = self._backend.asarray(host_buf[:nbytes].view(np.uint64))
            rbo_d = self._backend.asarray(rbo_h)
            rnnz_d = self._backend.asarray(rnnz_h)
            raw = _call_decode_packed_batch(
                meta,
                W_batch=W_d,
                nwords=nbytes // 8,
                rbo_batch=rbo_d,
                row_nnz_batch=rnnz_d,
                nslot=B,
                mode=self.mode,
                pipe=self.cpu_matrix.pipeline,
                batch_rows_h=rows,
                cols_h=self._cols_h,
                max_tokens=self.max_tokens,
                truncate_policy=self.truncate_policy,
                dtype=self.cpu_matrix.dtype,
                stream=None,
                check_errors=True,
            )
            x_out = self._wrap_output(raw, B)
            obs_out = self._gather_obs(rows)
            yield self._finalize_item(x_out, obs_out)

    def _iter_cpu(self, batches: list[np.ndarray], stats: EpochLoaderStats) -> Iterator[Any]:
        single_mat = (
            (self.cpu_matrix if self._cols_h is None else self.cpu_matrix[:, self._cols_h])
            if self.cpu_matrix is not None
            else None
        )
        count_h2d = self.device_str.startswith("cuda") or (self.as_torch and self._is_mps)

        for rows in batches:
            B = len(rows)
            if single_mat is not None and not single_mat.is_transposed:
                sub = single_mat.take_rows(rows)
            elif single_mat is not None:
                sub = single_mat[rows]
            else:
                sub = self._sscm_dataset._fetch_submatrix(rows)

            if self.mode == "dense":
                arr = sub.toarray()
                if count_h2d:
                    stats.h2d_payload_bytes += arr.nbytes
                raw: Any = arr
            elif self.mode == "csr":
                ip, ix, iv = sub.tocsr_arrays(indptr_int64=False)
                idx_dt = np.int64 if (ip.dtype == np.int64 or ix.dtype == np.int64) else np.int32
                ip = np.ascontiguousarray(ip, dtype=idx_dt)
                ix = np.ascontiguousarray(ix, dtype=idx_dt)
                iv = np.ascontiguousarray(iv)
                if count_h2d:
                    stats.h2d_payload_bytes += ip.nbytes + ix.nbytes + iv.nbytes
                raw = (ip, ix, iv)
            else:
                tb = sub.pack_tokens(max_tokens=self.max_tokens, truncate_policy=self.truncate_policy)
                if count_h2d:
                    stats.h2d_payload_bytes += tb.col_ids.nbytes + tb.values.nbytes + tb.lengths.nbytes
                raw = tb

            stats.batches += 1
            stats.cells += B
            x_out = self._wrap_output(raw, B)
            obs_out = self._gather_obs(rows)
            yield self._finalize_item(x_out, obs_out)
