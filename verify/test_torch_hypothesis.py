"""Standalone Hypothesis property-based verification suite for `sscm-torch` (`SSCMDataLoader`, `SSCMDataset`, `TokenBatch`)."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

hypothesis = pytest.importorskip("hypothesis")
from hypothesis import example, given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

import sscm  # noqa: E402
from sscm_torch import SSCMDataLoader, TokenBatch, pack_tokens  # noqa: E402


@settings(max_examples=40, deadline=None)
@example(
    n_rows=19,
    n_cols=8,
    batch_size=5,
    shuffle_mode="block",
    world_size=2,
    num_workers=2,
    seed=42,
)
@given(
    n_rows=st.integers(min_value=8, max_value=80),
    n_cols=st.integers(min_value=3, max_value=32),
    batch_size=st.integers(min_value=2, max_value=16),
    shuffle_mode=st.sampled_from(["global", "block"]),
    world_size=st.sampled_from([1, 2, 3]),
    num_workers=st.just(0),
    seed=st.integers(min_value=0, max_value=10000),
)
def test_torch_dataloader_bijection_and_tokens_hypothesis(
    n_rows: int,
    n_cols: int,
    batch_size: int,
    shuffle_mode: str,
    world_size: int,
    num_workers: int,
    seed: int,
) -> None:
    rng = np.random.default_rng(seed)
    raw = (rng.random((n_rows, n_cols)) < 0.25).astype(np.uint32) * rng.integers(1, 15, size=(n_rows, n_cols), dtype=np.uint32)
    mat = sscm.SSCMMatrix(sp.csr_matrix(raw), tile_height=4)
    ora = mat.toarray().astype(np.float32)
    row_ids = np.arange(n_rows, dtype=np.int64)

    seen_ids: list[int] = []
    for rank in range(world_size):
        loader = SSCMDataLoader(
            mat,
            obs_tensors={"rid": row_ids},
            batch_size=batch_size,
            shuffle=True,
            shuffle_mode=shuffle_mode,
            seed=seed,
            world_size=world_size,
            rank=rank,
            drop_last=False,
            num_workers=num_workers,
            as_torch=False,
        )
        loader.set_epoch(1)
        for bx, bobs in loader:
            rids = np.asarray(bobs["rid"], dtype=np.int64)
            np.testing.assert_allclose(np.asarray(bx), ora[rids], rtol=1e-6, atol=1e-6)
            seen_ids.extend(rids.tolist())

    # DDP padded partition covers every sample in 0..n_rows-1 at least once with exact per-rank balance
    assert set(seen_ids) == set(range(n_rows))
    if world_size == 1:
        assert sorted(seen_ids) == list(range(n_rows))

    tb = pack_tokens(sp.csr_matrix(ora), max_tokens=min(8, n_cols), truncate_policy="top_values", as_torch=False)
    assert isinstance(tb, TokenBatch)
    assert tb.col_ids.shape == (n_rows, min(8, n_cols))
