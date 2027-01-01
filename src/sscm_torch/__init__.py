"""PyTorch-native `Dataset` and `DataLoader` integration for `sscm` (`sscm_torch`)."""

from __future__ import annotations

__version__ = "0.1.0"

from ._dataset import SSCMDataset
from ._loader import SSCMDataLoader
from ._tensor import (
    EpochLoaderStats,
    TokenBatch,
    pack_tokens,
    sscm_collate,
)

__all__ = [
    "EpochLoaderStats",
    "SSCMDataLoader",
    "SSCMDataset",
    "TokenBatch",
    "__version__",
    "pack_tokens",
    "sscm_collate",
]
