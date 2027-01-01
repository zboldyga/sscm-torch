# `sscm-torch` API Reference

Complete reference for `sscm_torch` (`v0.1.0`), providing PyTorch `Dataset`, `DataLoader`, multi-GPU DDP epoch shuffling, and foundation-model token batching over [`sscm`](https://github.com/zboldyga/sscm) compressed count stores and lazy views.

---

## Classes

### `sscm_torch.SSCMDataset`

```python
SSCMDataset(
    data,
    *,
    cols=None,
    mode="dense",
    max_tokens=None,
    truncate_policy="top_values",
    obs_tensors=None,
    obs_keys=None,
    layer=None,
    dtype=None,
    as_torch=None,
    block_rows=4096,
    max_cached_blocks=24,
)
```

Map-style `torch.utils.data.Dataset` supporting vectorized `__getitems__` batch decoding over an `SSCMMatrix`, `DeviceSSCMMatrix`, `Store`, `AnnData`, `BackedAnnData`, `BackedSSCMMatrix`, `.h5ad` / `.zarr` / `.sscm` path, or sequence of shards.

**Parameters:**

- **`data`**: Single matrix/container/path or sequence of shards (concatenated virtually along observations without full-dataset inflation).
- **`cols`** (`Sequence[int] | np.ndarray | None`): Optional column subset (e.g., HVG indices); skips untouched compressed tiles during decoding.
- **`mode`** (`"dense" | "csr" | "tokens"`, default `"dense"`):
  - `"dense"`: Dense 2D batch `[B, G]` (or `[B, len(cols)]`).
  - `"csr"`: Sparse CSR batch (`torch.sparse_csr_tensor` when `as_torch=True`, else `(indptr, indices, data)`).
  - `"tokens"`: Padded jagged `TokenBatch(col_ids, values, lengths)` for transformer models (`-1` ID pad, `0.0` value pad).
- **`max_tokens`** (`int | None`): Maximum sequence width per row when `mode="tokens"` (`None` pads to the batch's longest row).
- **`truncate_policy`** (`"top_values" | "first"`, default `"top_values"`): Selection rule when a row exceeds `max_tokens` (`"top_values"` keeps highest values breaking ties by ascending column ID; `"first"` keeps the first `max_tokens` logical column IDs).
- **`obs_tensors`** (`Mapping[str, Any] | None`): Pre-built covariate arrays/tensors aligned with observations; when supplied (or extracted via `obs_keys`), yielded items become `(matrix_batch, obs_dict)`.
- **`obs_keys`** (`Sequence[str] | None`): Column names to extract from `AnnData.obs` (categoricals convert to `int64` codes).
- **`layer`** (`str | None`): Optional `AnnData.layers[layer]` key (uses `.X` when `None`).
- **`dtype`**: Optional output floating/count dtype override (`torch.float32`, `np.float32`, etc.).
- **`as_torch`** (`bool | None`): Return PyTorch tensors when `True` (default when `torch` is installed), or NumPy/SciPy arrays when `False`.
- **`block_rows`** (`int`, default `4096`) & **`max_cached_blocks`** (`int`, default `24`): LRU compressed-block cache sizing for backed `.h5ad` / `.zarr` shards.

---

### `sscm_torch.SSCMDataLoader`

```python
SSCMDataLoader(
    dataset,
    batch_size=1024,
    shuffle=None,
    sampler=None,
    batch_sampler=None,
    num_workers=0,
    collate_fn=None,
    pin_memory=False,
    drop_last=False,
    timeout=0,
    worker_init_fn=None,
    multiprocessing_context=None,
    generator=None,
    *,
    prefetch_factor=None,
    persistent_workers=False,
    pin_memory_device="",
    in_order=True,
    seed=0,
    shuffle_mode="auto",
    shuffle_buffer_rows=65536,
    block_rows=4096,
    cols=None,
    mode=None,
    max_tokens=None,
    truncate_policy=None,
    obs_tensors=None,
    obs_keys=None,
    layer=None,
    residence="auto",
    device=None,
    max_vram_store_bytes=6_442_450_944,
    dtype=None,
    backend=None,
    as_torch=None,
    rank=None,
    world_size=None,
)
```

`torch.utils.data.DataLoader` subclass accepting either an `SSCMDataset` or any raw `data` input accepted by `SSCMDataset`.

**SSCM-Specific Execution & Shuffling Parameters:**

- **`residence`** (`"auto" | "vram" | "stream" | "cpu"`, default `"auto"`):
  - `"vram"`: Keeps the compressed `Store` resident in GPU VRAM and decodes batches asynchronously on a CUDA prefetch stream (`0 B` per-epoch PCIe traffic).
  - `"stream"`: Keeps `0 B` of resident store in GPU VRAM; packs compressed row records into double-buffered pinned host memory and decodes them on a CUDA prefetch stream.
  - `"cpu"`: Decodes batches across SSCM's C worker pool (promoting in-RAM stores to `1x` POSIX shared memory when `num_workers > 0`) and transfers outputs to `"cuda"`, `"mps"` (Apple Silicon), or `"cpu"`.
  - `"auto"`: Selects `"vram"` when a CUDA backend is active (`num_workers == 0`) and the compressed store fits within `max_vram_store_bytes` (default `6 GiB`), `"stream"` for larger CUDA workloads, and `"cpu"` otherwise.
- **`shuffle_mode`** (`"auto" | "global" | "block"`, default `"auto"`):
  - `"global"`: Exact Fisher–Yates permutation across all observations (default for in-memory and `.sscm` `mmap` stores).
  - `"block"`: Permuted contiguous disk blocks paired with a rolling compressed reservoir of `shuffle_buffer_rows` rows (default for backed `.h5ad` / `.zarr` containers).
- **`seed`** (`int`, default `0`): Base seed combined deterministically with epoch index via `SeedSequence([seed, epoch])`.
- **`rank` / `world_size`** (`int | None`): Distributed Data Parallel (DDP) partition parameters (auto-detected from `torch.distributed` when initialized).

**Key Attributes & Methods:**

- **`loader.set_epoch(epoch: int) -> None`**: Set the epoch index for deterministic multi-GPU / multi-epoch shuffling (`loader.epoch` reports the upcoming epoch index).
- **`loader.last_epoch_stats`** (`EpochLoaderStats`): Telemetry (`batches`, `cells`, `h2d_payload_bytes`, `residence`) from the most recently completed epoch.

---

### `sscm_torch.TokenBatch`

`NamedTuple` `(col_ids, values, lengths)` re-exported from `sscm`:

- `col_ids`: `(B, W)` `int32` / `torch.int32` feature indices (`-1` in padding positions `[lengths[b], W)`).
- `values`: `(B, W)` `float32` / `torch.float32` expression values (`0.0` in padding positions).
- `lengths`: `(B,)` `int32` / `torch.int32` active token count per row (`min(row_nnz, W)`).

---

### `sscm_torch.EpochLoaderStats`

Dataclass `(batches: int, cells: int, h2d_payload_bytes: int, residence: str)` recording host-to-device compressed payload traffic and batch counts on `loader.last_epoch_stats`.

---

## Functions

### `sscm_torch.pack_tokens`

```python
pack_tokens(
    matrix,
    rows=None,
    *,
    max_tokens=None,
    truncate_policy="top_values",
    as_torch=False,
) -> TokenBatch
```

Pack selected rows (or all rows when `rows=None`) of an `SSCMMatrix` into a `TokenBatch`, returning PyTorch tensors when `as_torch=True`.

### `sscm_torch.sscm_collate(batch)`

`spawn`-safe passthrough collate function used automatically by `SSCMDataLoader` to unwrap vectorized worker batches and CSR carriers.

---

## Usage Examples

### Dense HVG Mini-Batch Training on CUDA or Apple Silicon

```python
import numpy as np
import sscm
from sscm_torch import SSCMDataLoader

X = sscm.read("atlas_sscm.h5ad", elem="X")
scale = (1e4 / np.maximum(X.sum(axis=1, dtype=np.float64), 1.0)).astype(np.float32)
Y = np.log1p(X.astype(np.float32) * scale[:, None])

loader = SSCMDataLoader(
    Y,
    batch_size=2048,
    shuffle=True,
    cols=np.arange(2000),   # decode only selected HVG columns
    residence="auto",       # "vram", "stream", or "cpu"
    device="cuda",          # or "mps" / "cpu"
)

for epoch in range(5):
    loader.set_epoch(epoch)
    for batch in loader:
        pass
```

### Foundation-Model Jagged Token Sequences with `obs` Covariates

```python
from sscm_torch import SSCMDataLoader

loader = SSCMDataLoader(
    "atlas_sscm.h5ad",
    batch_size=512,
    shuffle=True,
    mode="tokens",
    max_tokens=2048,
    truncate_policy="top_values",
    obs_keys=["cell_type", "donor_id"],
)

for tokens, obs_batch in loader:
    # tokens.col_ids, tokens.values, tokens.lengths
    # obs_batch["cell_type"], obs_batch["donor_id"]
    break
```
