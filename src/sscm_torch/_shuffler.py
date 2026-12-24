"""Collision-free `SeedSequence([seed, epoch])` RNG, `global` & `block` reservoir schedules, and `_SSCMSampler`."""

from __future__ import annotations

from collections.abc import Iterator
import math
from typing import Literal

import numpy as np

from ._tensor import _SamplerBase


def _make_epoch_rng(seed: int, epoch: int, *extra: int) -> np.random.Generator:
    """Construct a collision-free `PCG64` `Generator` via `SeedSequence([seed, epoch, ...])`.

    Guarantees distinct streams across all `(seed, epoch)` pairs — e.g. `(seed=0, epoch=1)` and
    `(seed=1, epoch=0)` never collide — while handling negative seeds safely.
    """
    seq_vals: list[int] = []
    all_nonneg = True
    raw_seq = (int(seed), int(epoch), *(int(x) for x in extra))
    for v in raw_seq:
        if v < 0:
            all_nonneg = False
            break
    if all_nonneg:
        return np.random.default_rng(list(raw_seq))
    for v in raw_seq:
        if v < 0:
            seq_vals.extend([1, (-v) & ((1 << 64) - 1)])
        else:
            seq_vals.extend([0, v & ((1 << 64) - 1)])
    return np.random.default_rng(seq_vals)


def _block_reservoir_order_from_blocks(
    blk_ids: np.ndarray,
    block_rows: int,
    n_obs: int,
    batch_size: int,
    shuffle_buffer_rows: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate a 1D row index sequence over `blk_ids` using a rolling half-buffer reservoir.

    Every `~shuffle_buffer_rows // 2` emitted rows, the surviving half of the reservoir merges with
    the next group of permuted blocks and re-permutes uniformly — keeping consecutive batches inside
    a cache-hot working set while maintaining continuous multi-generation mixing right through the
    final batch of the epoch (`set(out)` equals the exact union of rows in `blk_ids`).
    """
    if len(blk_ids) == 0 or n_obs == 0:
        return np.empty(0, dtype=np.int64)

    B = max(1, int(batch_size))
    eff_buf = max(2 * B, int(shuffle_buffer_rows))
    half_rows = max(B, (eff_buf // (2 * B)) * B)
    init_blks = max(1, math.ceil(eff_buf / block_rows))
    step_blks = max(1, math.ceil(half_rows / block_rows))

    def _expand_blocks(bids: np.ndarray) -> np.ndarray:
        s_bids = np.sort(bids)
        parts = [
            np.arange(int(b) * block_rows, min((int(b) + 1) * block_rows, n_obs), dtype=np.int64)
            for b in s_bids
        ]
        return np.concatenate(parts) if parts else np.empty(0, dtype=np.int64)

    total_rows = sum(min((int(b) + 1) * block_rows, n_obs) - int(b) * block_rows for b in blk_ids)
    out = np.empty(total_rows, dtype=np.int64)
    w_pos = 0

    b_cur = 0
    first_chunk = blk_ids[:init_blks]
    buf = _expand_blocks(first_chunk)
    b_cur += len(first_chunk)

    while True:
        m_cur = len(buf)
        perm = rng.permutation(m_cur)
        if b_cur < len(blk_ids):
            n_emit_batches = max(1, (m_cur // 2) // B)
            emit_end = min(n_emit_batches * B, (m_cur // B) * B)
            if emit_end == 0:
                emit_end = m_cur
            emitted = buf[perm[:emit_end]]
            out[w_pos : w_pos + len(emitted)] = emitted
            w_pos += len(emitted)

            surv = buf[perm[emit_end:]]
            nxt_blks = blk_ids[b_cur : b_cur + step_blks]
            b_cur += len(nxt_blks)
            inc = _expand_blocks(nxt_blks)
            buf = np.concatenate([surv, inc]) if len(surv) > 0 else inc
        else:
            emitted = buf[perm]
            out[w_pos : w_pos + len(emitted)] = emitted
            w_pos += len(emitted)
            break

    return out


def _build_epoch_row_order(
    n_obs: int,
    *,
    batch_size: int,
    shuffle: bool,
    shuffle_mode: Literal["global", "block"],
    seed: int,
    epoch: int,
    block_rows: int = 4096,
    shuffle_buffer_rows: int = 65536,
    drop_last: bool = False,
    rank: int = 0,
    world_size: int = 1,
    num_workers: int = 0,
    worker_disjoint_blocks: bool = False,
) -> np.ndarray:
    """Build deterministic 1D `int64` epoch row sequence for `rank` in `0 .. world_size - 1`.

    Guarantees:
    - Synchronized `[seed, epoch]` RNG across all `world_size` DDP ranks so ranks receive disjoint
      partitions of one global epoch permutation with **identical sample and batch counts** per rank
      (preventing DDP `all_reduce` hangs).
    - When `worker_disjoint_blocks=True` (`num_workers > 1` on backed datasets in `block` mode),
      interleaves `B`-sized batches from `num_workers` disjoint block streams so PyTorch's
      round-robin worker dispatcher assigns disjoint disk blocks to each worker (`1.0x` total I/O!).
    """
    if n_obs <= 0:
        return np.empty(0, dtype=np.int64)

    B = max(1, int(batch_size))
    W_ddp = max(1, int(world_size))
    R_ddp = int(rank)
    blk_r = max(1, int(block_rows))

    if not shuffle:
        global_order = np.arange(n_obs, dtype=np.int64)
        if W_ddp == 1:
            limit = (n_obs // B) * B if drop_last else n_obs
            return global_order[:limit]
        if drop_last:
            batches_per_rank = n_obs // (W_ddp * B)
            n_per_rank = batches_per_rank * B
            if n_per_rank == 0:
                return np.empty(0, dtype=np.int64)
            return global_order[R_ddp * n_per_rank : (R_ddp + 1) * n_per_rank]
        n_per_rank = math.ceil(n_obs / W_ddp)
        tot = n_per_rank * W_ddp
        if tot > n_obs:
            global_order = np.concatenate([global_order, global_order[: tot - n_obs]])
        return global_order[R_ddp * n_per_rank : (R_ddp + 1) * n_per_rank]

    rng = _make_epoch_rng(seed, epoch)

    if shuffle_mode == "global":
        global_order = rng.permutation(n_obs).astype(np.int64, copy=False)
        if W_ddp == 1:
            limit = (n_obs // B) * B if drop_last else n_obs
            return global_order[:limit]
        if drop_last:
            batches_per_rank = n_obs // (W_ddp * B)
            n_per_rank = batches_per_rank * B
            if n_per_rank == 0:
                return np.empty(0, dtype=np.int64)
            return np.ascontiguousarray(global_order[R_ddp : W_ddp * n_per_rank : W_ddp])
        n_per_rank = math.ceil(n_obs / W_ddp)
        tot = n_per_rank * W_ddp
        if tot > n_obs:
            global_order = np.concatenate([global_order, global_order[: tot - n_obs]])
        return np.ascontiguousarray(global_order[R_ddp:tot:W_ddp])

    # `shuffle_mode == "block"`
    n_blocks = (n_obs + blk_r - 1) // blk_r
    blk_perm = rng.permutation(n_blocks)

    if W_ddp == 1:
        nw = int(num_workers)
        if worker_disjoint_blocks and nw > 1 and n_blocks >= nw:
            w_full_batches: list[list[np.ndarray]] = []
            tails: list[np.ndarray] = []
            buf_per_w = max(2 * B, int(shuffle_buffer_rows) // nw)
            for w in range(nw):
                w_rng = _make_epoch_rng(seed, epoch, w + 1)
                w_order = _block_reservoir_order_from_blocks(
                    blk_perm[w::nw], blk_r, n_obs, B, buf_per_w, w_rng
                )
                n_full = (len(w_order) // B) * B
                w_full_batches.append([w_order[i : i + B] for i in range(0, n_full, B)])
                if n_full < len(w_order):
                    tails.append(w_order[n_full:])

            interleaved: list[np.ndarray] = []
            max_len = max((len(lst) for lst in w_full_batches), default=0)
            for step_i in range(max_len):
                for w in range(nw):
                    if step_i < len(w_full_batches[w]):
                        interleaved.append(w_full_batches[w][step_i])
            if tails:
                tail_cat = np.concatenate(tails)
                tail_cat = tail_cat[rng.permutation(len(tail_cat))]
                interleaved.append(tail_cat)
            flat = np.concatenate(interleaved) if interleaved else np.empty(0, dtype=np.int64)
        else:
            flat = _block_reservoir_order_from_blocks(
                blk_perm, blk_r, n_obs, B, shuffle_buffer_rows, rng
            )
        limit = (n_obs // B) * B if drop_last else n_obs
        return flat[:limit]

    # Multi-GPU (`W_ddp > 1`) block shuffle: assign disjoint blocks `blk_perm[r::W_ddp]` per rank for
    # disk locality, then balance exact sample counts across all ranks so batch counts match 100%!
    rank_orders: list[np.ndarray] = []
    for r in range(W_ddp):
        r_rng = _make_epoch_rng(seed, epoch, 10_000 + r)
        ro = _block_reservoir_order_from_blocks(
            blk_perm[r::W_ddp], blk_r, n_obs, B, shuffle_buffer_rows, r_rng
        )
        rank_orders.append(ro)

    combined = np.concatenate(rank_orders)
    if drop_last:
        batches_per_rank = n_obs // (W_ddp * B)
        n_per_rank = batches_per_rank * B
        if n_per_rank == 0:
            return np.empty(0, dtype=np.int64)
        return np.ascontiguousarray(combined[R_ddp * n_per_rank : (R_ddp + 1) * n_per_rank])

    n_per_rank = math.ceil(n_obs / W_ddp)
    tot = n_per_rank * W_ddp
    if tot > n_obs:
        combined = np.concatenate([combined, combined[: tot - n_obs]])
    return np.ascontiguousarray(combined[R_ddp * n_per_rank : (R_ddp + 1) * n_per_rank])


class _SSCMSampler(_SamplerBase):
    """Epoch-aware PyTorch `Sampler` generating `[seed, epoch]` `global` or `block` permutations."""

    def __init__(
        self,
        n_obs: int,
        *,
        batch_size: int,
        shuffle: bool,
        shuffle_mode: Literal["global", "block"],
        seed: int,
        block_rows: int = 4096,
        shuffle_buffer_rows: int = 65536,
        drop_last: bool = False,
        rank: int = 0,
        world_size: int = 1,
        num_workers: int = 0,
        worker_disjoint_blocks: bool = False,
    ) -> None:
        self.n_obs = int(n_obs)
        self.batch_size = max(1, int(batch_size))
        self.shuffle = bool(shuffle)
        self.shuffle_mode: Literal["global", "block"] = shuffle_mode
        self.seed = int(seed)
        self.block_rows = max(1, int(block_rows))
        self.shuffle_buffer_rows = max(1, int(shuffle_buffer_rows))
        self.drop_last = bool(drop_last)
        self.rank = int(rank)
        self.world_size = max(1, int(world_size))
        self.num_workers = max(0, int(num_workers))
        self.worker_disjoint_blocks = bool(worker_disjoint_blocks)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    @property
    def num_samples(self) -> int:
        if self.n_obs <= 0:
            return 0
        if self.world_size == 1:
            if self.drop_last:
                return (self.n_obs // self.batch_size) * self.batch_size
            return self.n_obs
        if self.drop_last:
            return (self.n_obs // (self.world_size * self.batch_size)) * self.batch_size
        return math.ceil(self.n_obs / self.world_size)

    def __len__(self) -> int:
        return self.num_samples

    def _epoch_array(self) -> np.ndarray:
        return _build_epoch_row_order(
            self.n_obs,
            batch_size=self.batch_size,
            shuffle=self.shuffle,
            shuffle_mode=self.shuffle_mode,
            seed=self.seed,
            epoch=self.epoch,
            block_rows=self.block_rows,
            shuffle_buffer_rows=self.shuffle_buffer_rows,
            drop_last=self.drop_last,
            rank=self.rank,
            world_size=self.world_size,
            num_workers=self.num_workers,
            worker_disjoint_blocks=self.worker_disjoint_blocks,
        )

    def __iter__(self) -> Iterator[int]:
        return iter(self._epoch_array().tolist())
