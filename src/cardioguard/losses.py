"""Losses for heavily imbalanced beat classification."""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """Multi-class focal loss (Lin et al., 2017).

    ``alpha`` re-weights classes, ``gamma`` down-weights already-easy examples.
    With N beats outnumbering F beats by ~100:1, plain cross-entropy converges
    to the degenerate "always N" solution; the (1-p)^gamma term keeps gradient
    mass on the rare classes the model still gets wrong.
    """

    def __init__(
        self,
        alpha: Optional[torch.Tensor] = None,
        gamma: float = 2.0,
        reduction: str = "mean",
        label_smoothing: float = 0.0,
    ):
        super().__init__()
        self.gamma = float(gamma)
        self.reduction = reduction
        self.label_smoothing = float(label_smoothing)
        if alpha is not None:
            self.register_buffer("alpha", alpha.float())
        else:
            self.alpha = None

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(
            logits, target, reduction="none", label_smoothing=self.label_smoothing
        )
        # NOTE: must be out-of-place. exp() saves its own output for backward,
        # so an in-place clamp_ here bumps the version counter and makes
        # loss.backward() raise.
        pt = torch.exp(-ce).clamp(min=1e-8, max=1.0)
        loss = (1.0 - pt) ** self.gamma * ce
        if self.alpha is not None:
            loss = loss * self.alpha.to(logits.device)[target]
        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


def inverse_frequency_alpha(
    class_counts: Sequence[int], normalize: bool = True, eps: float = 1.0
) -> torch.Tensor:
    """Inverse-frequency class weights, normalised to mean 1 so the loss scale
    (and therefore a sensible learning rate) does not depend on the dataset."""
    counts = np.asarray(class_counts, dtype=np.float64)
    w = 1.0 / (counts + eps)
    if normalize:
        w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32)


def build_loss(cfg: dict, class_counts: Sequence[int]) -> nn.Module:
    t = cfg["train"]
    kind = t.get("loss", "focal")
    smoothing = float(t.get("label_smoothing", 0.0))

    if kind == "ce":
        return nn.CrossEntropyLoss(label_smoothing=smoothing)

    alpha_cfg = t.get("focal_alpha", "auto")
    if alpha_cfg == "auto":
        alpha = inverse_frequency_alpha(class_counts)
    elif alpha_cfg in (None, "none", False):
        alpha = None
    else:
        alpha = torch.tensor(list(alpha_cfg), dtype=torch.float32)

    if kind == "weighted_ce":
        return nn.CrossEntropyLoss(weight=alpha, label_smoothing=smoothing)
    if kind == "focal":
        return FocalLoss(
            alpha=alpha,
            gamma=float(t.get("focal_gamma", 2.0)),
            label_smoothing=smoothing,
        )
    raise ValueError(f"Unknown loss: {kind!r}")
