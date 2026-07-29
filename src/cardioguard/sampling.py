"""Class-balanced sampling for the training loader."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
from torch.utils.data import WeightedRandomSampler


def balanced_sampler(
    labels: Sequence[int], n_classes: int = 5, num_samples: int | None = None
) -> WeightedRandomSampler:
    """Sample each beat with probability inversely proportional to its class
    frequency, so an epoch is roughly class-uniform.

    Combined with focal loss this is what moves macro-F1 away from the
    "predict N for everything" degenerate solution — accuracy barely notices,
    which is exactly why accuracy is the wrong headline metric here.
    """
    y = np.asarray(labels, dtype=np.int64)
    counts = np.bincount(y, minlength=n_classes).astype(np.float64)
    per_class_w = np.zeros_like(counts)
    nz = counts > 0
    per_class_w[nz] = 1.0 / counts[nz]
    weights = per_class_w[y]
    return WeightedRandomSampler(
        weights=torch.as_tensor(weights, dtype=torch.double),
        num_samples=int(num_samples or len(y)),
        replacement=True,
    )
