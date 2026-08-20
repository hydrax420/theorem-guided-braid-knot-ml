"""
core/seeding.py — Reproducibility utilities.

Single entry point for seeding all sources of randomness used by this
project. Call set_seed(seed) at the top of any training or evaluation
script before constructing datasets or models.
"""

from __future__ import annotations

import os
import random


def set_seed(seed: int = 42, deterministic: bool = True) -> None:
    """
    Seed Python, NumPy, and PyTorch (CPU + all visible CUDA devices),
    and optionally enable deterministic cuDNN.

    Args:
        seed: master seed value.
        deterministic: if True, also sets the CUBLAS workspace config and
            disables cuDNN benchmarking so re-runs produce identical
            results (at the cost of throughput).
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)

    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:  # pragma: no cover
        pass

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        if deterministic:
            # Avoid non-deterministic cuBLAS GEMMs.
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:  # pragma: no cover
        pass


def torch_generator(seed: int):
    """Return a torch.Generator pre-seeded with `seed` (for random_split etc.)."""
    import torch

    return torch.Generator().manual_seed(seed)
