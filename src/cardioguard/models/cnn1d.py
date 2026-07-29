"""1-D CNN for single-lead beat classification.

Deliberately small and fully convolutional up to the head: the final conv block
keeps a temporal axis so Grad-CAM produces a saliency curve that can be mapped
back onto the beat in samples, not just a class score.
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """Two conv layers + residual shortcut, then max-pool by 2."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 7, dropout: float = 0.0):
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, padding=pad, bias=False)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, padding=pad, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.act = nn.ReLU(inplace=True)
        self.drop = nn.Dropout(dropout)
        self.short = (
            nn.Identity() if in_ch == out_ch else nn.Conv1d(in_ch, out_ch, 1, bias=False)
        )
        self.pool = nn.MaxPool1d(2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.short(x)
        h = self.act(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        h = self.act(h + identity)
        h = self.drop(h)
        return self.pool(h)


class CNN1D(nn.Module):
    def __init__(
        self,
        n_classes: int = 5,
        base_channels: int = 32,
        n_blocks: int = 4,
        kernel_size: int = 7,
        dropout: float = 0.3,
        in_channels: int = 1,
    ):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, base_channels, 15, padding=7, bias=False),
            nn.BatchNorm1d(base_channels),
            nn.ReLU(inplace=True),
        )
        blocks = []
        ch = base_channels
        for i in range(n_blocks):
            out_ch = base_channels * (2 ** i)
            blocks.append(ConvBlock(ch, out_ch, kernel_size, dropout))
            ch = out_ch
        self.blocks = nn.Sequential(*blocks)
        self.feature_channels = ch
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(ch, n_classes))

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """``(B, 1, T) -> (B, C, T')`` — the map Grad-CAM hooks into."""
        return self.blocks(self.stem(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.forward_features(x)
        return self.head(self.pool(f).flatten(1))


def build_model(cfg: Dict) -> CNN1D:
    m = cfg["model"]
    name = m.get("name", "cnn1d")
    if name != "cnn1d":
        raise ValueError(f"Unknown model: {name!r}")
    return CNN1D(
        n_classes=m.get("n_classes", 5),
        base_channels=m.get("base_channels", 32),
        n_blocks=m.get("n_blocks", 4),
        kernel_size=m.get("kernel_size", 7),
        dropout=m.get("dropout", 0.3),
    )


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
