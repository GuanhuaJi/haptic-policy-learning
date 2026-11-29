"""Reproducibility helpers (best-effort).

This repo has multiple sources of randomness (Python, NumPy, Torch, CuDNN, etc.).
We centralize seed-setting so training scripts can apply a single experiment seed.
"""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_seed(seed: int, *, deterministic: bool = False) -> None:
    """Seed Python/NumPy/Torch RNGs.

    Notes:
    - Setting PYTHONHASHSEED is best-effort at runtime (most effective if set
      before Python starts), but it's still helpful for subprocess-style sweeps.
    - Deterministic mode can reduce throughput and is not a guarantee for every op.
    """
    seed = int(seed)

    os.environ.setdefault("PYTHONHASHSEED", str(seed))

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:
            # Older torch versions may not support this API; ignore.
            pass

