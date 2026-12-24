# `sscm.torch` Refactor Notes

Notes for a follow-up refactor of `src/sscm/torch.py` (currently 3,258 lines) to simplify maintenance, eliminate duplicated CUDA prefetch loops, and align with standard PyTorch patterns.

---

## 1. Core Architectural Issues in `src/sscm/torch.py`

### A. God Class & 467-Line Constructor
- `SSCMDataLoader` (`L1375-L3248`, **1,874 lines**) and its `__init__` (`L1383-L1849`, **467 lines**) combine five separate responsibilities:
  1. Multi-source / multi-shard input normalization (`SSCMMatrix`, `DeviceSSCMMatrix`, `AnnData`, `BackedSSCMMatrix`, `.sscm`/`.zarr`/`.h5ad` paths)
  2. Shuffling & epoch planning (`global` vs. `block` reservoir)
  3. Disk-backed chunk prefetching (`ThreadPoolExecutor`)
  4. CUDA stream double-buffering & on-device unpacking (`decode_packed_batch` / `read_*`)
  5. Subclassing `torch.utils.data.DataLoader`
- **Refactor direction:** Split into small, composable pieces (e.g., source adapter, batch-plan/reservoir iterator, reusable CUDA prefetch helper, and thin loader facade).

### B. Eight Separate `__iter__` Paths with Duplicated CUDA Prefetch Logic
- `SSCMDataLoader.__iter__` (`L2007-L2046`) branches into 8 separate iterator methods:
  - `_iter_multiprocess_stream` (`L2154-L2320`, 167 lines)
  - `_iter_multiprocess_cpu` (`L2148`)
  - `_iter_single_unbatched` (`L2047`)
  - `_iter_custom_collate_single` (`L2058`)
  - `_iter_backed_reservoir` (`L2626-L2872`, 247 lines)
  - `_iter_window_gpu_stream` (`L2353-L2506`, 154 lines)
  - `_iter_vram` (`L2875`)
  - `_iter_stream` (`L2944-L3208`, 265 lines)
  - `_iter_cpu`
- Four of these independently manage `torch.cuda.Stream` double-buffering, pinned host staging, and `decode_packed_batch(...)` calls.
- **Refactor direction:** Unify compressed-packet production (whether from in-RAM store, backed reservoir, or multiprocessing workers) into one stream of packed batches feeding a **single** CUDA prefetch/decode pipeline.

### C. Subclassing `torch.utils.data.DataLoader` While Bypassing It
- `SSCMDataLoader` subclasses `torch.utils.data.DataLoader` and overrides `__iter__` (`# type: ignore[override]`), bypassing `super().__iter__()` on 6 of the 8 execution paths.
- This is fragile across PyTorch versions and can break wrappers (PyTorch Lightning, Accelerate, Hugging Face Trainer) that inspect or wrap `DataLoader` internals.
- **Refactor direction:** Decide cleanly between:
  1. Standard PyTorch composition: a clean batched `Dataset` / `IterableDataset` + `BatchSampler` passed to a vanilla `torch.utils.data.DataLoader` (keeping GPU unpack in a small prefetch wrapper around the loader), **or**
  2. A standalone iterable class (not inheriting `DataLoader`) when bypassing PyTorch's worker/collation loop completely.

### D. Subtle State & Scope Quirks
- **Silent epoch mutation (`L2008-L2009`):** `__iter__` auto-increments `self._epoch` on every call, so peeking at one batch (`next(iter(loader))`) silently advances the epoch RNG seed (diverging from `DistributedSampler`, where `set_epoch()` is explicit). Make epoch advancement predictable or document/guard peeking.
- **Non-PyTorch / IPC bloat:** Evaluate whether `as_torch=False` (returning raw NumPy arrays from `sscm.torch`) and `_PipeTensorBox` (`L501-L558`, `/dev/shm` workaround) are still needed or can be isolated/simplified.

---

## 2. Related Packaging & Scope Items to Decide Alongside Refactor

- **Lazy submodule imports in `src/sscm/__init__.py` (`L7`):** Currently eagerly imports `cuda`, `linalg`, `scverse`, and `torch` on `import sscm`. Switch to PEP 562 `__getattr__` lazy loading so `import sscm` doesn't parse `torch.py` / `cuda/` / `scverse.py` unless accessed.
- **Move `src/sscm/cuda/emu.h` out of the wheel:** `emu.h` (298 lines) is a C++20 CPU warp emulator used only by tests (`tests/test_gpu_emu_and_torch.py`, `tests/test_isa_and_wave64.py`), not at runtime; keep it in `tests/` (or exclude from `package-data` in `pyproject.toml`).
- **Evaluate `sscm.cuda` scope (~4,900 lines total):** ~75–80% of `cuda/` is used by `SSCMDataLoader` (decoder + `read_dense`/`read_csr`/`read_tokens`/`decode_packed_batch`); ~700 lines are standalone GPU `SpMM`/`rSpMM`/reductions (`kernels.cu:1740-2070`, `_device_matrix.py:1277-1650`) unused by the DataLoader.
- **Evaluate package boundaries before v1 API freeze:** Consider whether `sscm.torch` (and/or `sscm.scverse` compatibility shims) should live in separate packages (`sscm-torch`, `sscm-scverse`) to keep core `sscm` lean and independent of PyTorch / upstream scverse release cycles.

---

## 3. Existing Tests to Keep Passing During Refactor
- `tests/test_gpu_emu_and_torch.py` — CPU-emulated GPU + `SSCMDataLoader` parity across `residence` (`vram`, `stream`, `cpu`) and `mode` (`dense`, `csr`, `tokens`).
- `tests/test_torch_dataloader_v2.py` — DataLoader v2 shuffling, multi-shard, backed reservoir, and multiprocessing tests.
- `tests/test_gpu_hardware.py` — Real CUDA GPU (`CupyBackend` + `torch.cuda`) parity tests (run on GPU host before merging).
