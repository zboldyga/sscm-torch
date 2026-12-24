# `sscm-torch` — PyTorch `Dataset` & `DataLoader` for `sscm` (`v1.0.0`)

`sscm-torch` (`sscm_torch`) provides PyTorch-native `SSCMDataset` and `SSCMDataLoader` integration for [`sscm`](https://github.com/zboldyga/sscm) (`SSCMMatrix`, `DeviceSSCMMatrix`, `AnnData`, `BackedAnnData`, `.sscm`, `.zarr`, `.h5ad`, and multi-shard corpora).

## Installation

```bash
pip install "sscm-torch[torch]"
```

PyTorch is imported lazily at runtime so NumPy/SciPy workflows (`as_torch=False`) can also run in environments without `torch` installed.

## Public API

- `SSCMDataset(data, *, cols=None, mode="dense", ...)` — map-style dataset with vectorized `__getitems__` batch decoding.
- `SSCMDataLoader(dataset, batch_size=1024, shuffle=False, ...)` — `torch.utils.data.DataLoader` subclass with multi-GPU DDP epoch partitioning and CUDA stream prefetching.
- `TokenBatch(col_ids, values, lengths)` — padded jagged token batch `NamedTuple` re-exported from `sscm`.
- `pack_tokens(matrix, rows=None, *, max_tokens=None, truncate_policy="top_values", as_torch=False)` — pack sparse rows into a `TokenBatch`.
- `sscm_collate(batch)` — `spawn`-safe batch passthrough and worker CSR unwrapper.
- `EpochLoaderStats` — per-epoch batch, row, and host-to-device byte telemetry.

## Features

- **Four batch representations (`mode`):**
  - `mode="dense", cols=None`: full-feature dense batch `[B, G]`.
  - `mode="dense", cols=hvg_idx`: column-subsetted dense batch `[B, len(cols)]` skipping untouched compressed tiles.
  - `mode="csr"`: sparse CSR batch (`torch.sparse_csr_tensor` when `as_torch=True`, or `(indptr, indices, data)`).
  - `mode="tokens"`: padded jagged foundation-model `TokenBatch(col_ids, values, lengths)` (`-1` / `0.0` pad).
- **Three memory & device execution strategies (`residence`):**
  - `"vram"`: entire compressed `Store` resides in GPU VRAM with async prefetch CUDA stream decode and zero per-epoch PCIe traffic.
  - `"stream"`: compressed `Store` stays in host RAM / `mmap` / rolling compressed reservoir (`0 B` resident store in VRAM); compact compressed grid-row packets stream over pinned memory onto a CUDA prefetch stream for warp-synchronous GPU decode.
  - `"cpu"`: multi-threaded CPU decode (single-process or `num_workers > 0` multiprocessing over `1x` POSIX shared memory / `mmap`) with device transfer to `"cuda"`, `"mps"` (Apple Silicon), or `"cpu"`.
- **Collision-free `SeedSequence([seed, epoch])` shuffling (`shuffle_mode`):**
  - `"global"`: exact Fisher–Yates permutation for in-memory and zero-copy `.sscm` `mmap` stores.
  - `"block"`: permuted contiguous blocks with a rolling half-buffer compressed reservoir and coalesced forward-sorted disk reads for out-of-core `.zarr` / `.h5ad` / multi-shard datasets.
  - `"auto"` (default): automatically selects `"global"` for in-RAM / `.sscm` `mmap` inputs and `"block"` for backed disk containers.
