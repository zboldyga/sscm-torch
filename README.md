# `sscm-torch`

PyTorch `SSCMDataset` and `SSCMDataLoader` integration for [`sscm`](https://github.com/zboldyga/sscm), supporting dense batches, sparse CSR tensors, and padded foundation-model token sequences across VRAM-resident, GPU-streamed, and multi-worker CPU execution. See the main [`sscm` repository](https://github.com/zboldyga/sscm) for an overview of the SSCM format and compute engine.

## Installation & Usage

```bash
pip install "sscm[io]" "sscm-torch[torch]"
```

```python
import numpy as np
import sscm
from sscm_torch import SSCMDataLoader

X = sscm.read("atlas_sscm.h5ad", elem="X")
scale = (1e4 / np.maximum(X.sum(axis=1, dtype=np.float64), 1.0)).astype(np.float32)
Y = np.log1p(X.astype(np.float32) * scale[:, None])

loader = SSCMDataLoader(
    Y,
    batch_size=1024,
    shuffle=True,
    mode="tokens",          # "dense", "csr", or "tokens"
    max_tokens=2048,
    residence="auto",       # "vram", "stream", or "cpu"
)

for epoch in range(3):
    loader.set_epoch(epoch)
    for batch in loader:
        pass
```

## API Documentation

See the [`sscm-torch` API Reference](https://github.com/zboldyga/sscm-torch/blob/main/docs/api.md) for complete documentation of `SSCMDataset`, `SSCMDataLoader`, `pack_tokens`, `TokenBatch`, `EpochLoaderStats`, residence modes, out-of-core block shuffling, and multi-GPU DDP partitioning.

## Contributions and Feedback

This project does not accept external code contributions or pull requests. Feedback, questions, bug reports, and critique from the scientific community are nonetheless deeply valued and appreciated; opening a [GitHub Issue](https://github.com/zboldyga/sscm-torch/issues) is the best way to ask questions or start a conversation.

## License

Distributed under the [BSD 3-Clause License](https://github.com/zboldyga/sscm-torch/blob/main/LICENSE).
