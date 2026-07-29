"""Cached beat arrays + a torch Dataset that can apply corruptions on the fly."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from cardioguard.data.segment import SegmentConfig, segment_records


class BeatDataset(Dataset):
    """Single-lead beats as ``(1, window)`` float tensors.

    ``transform`` receives a 1-D float32 numpy array (one beat) and must return
    one of the same shape — this is where corruptions are injected at test time.
    """

    def __init__(
        self,
        x: np.ndarray,
        y: np.ndarray,
        record_id: Optional[np.ndarray] = None,
        transform: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    ) -> None:
        if len(x) != len(y):
            raise ValueError(f"x/y length mismatch: {len(x)} vs {len(y)}")
        self.x = np.ascontiguousarray(x, dtype=np.float32)
        self.y = np.ascontiguousarray(y, dtype=np.int64)
        self.record_id = record_id
        self.transform = transform

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int):
        beat = self.x[idx]
        if self.transform is not None:
            beat = np.asarray(self.transform(beat), dtype=np.float32)
        return torch.from_numpy(beat.copy()).unsqueeze(0), int(self.y[idx])

    @property
    def class_counts(self) -> np.ndarray:
        return np.bincount(self.y, minlength=5)

    def with_transform(self, transform) -> "BeatDataset":
        """Cheap view of the same beats with a different corruption applied."""
        return BeatDataset(self.x, self.y, self.record_id, transform)


def _cache_path(cache_dir: str | Path, name: str, cfg: SegmentConfig) -> Path:
    tag = f"{name}_lead{cfg.lead}_{cfg.pre_samples}-{cfg.post_samples}_{cfg.normalize}"
    return Path(cache_dir) / f"{tag}.npz"


def load_split(
    records: Sequence[str],
    name: str,
    data_root: str | Path,
    cache_dir: str | Path,
    cfg: SegmentConfig,
    rebuild: bool = False,
) -> Dict[str, np.ndarray]:
    """Segment ``records`` once, then reuse the ``.npz`` cache on later runs."""
    path = _cache_path(cache_dir, name, cfg)
    if path.exists() and not rebuild:
        with np.load(path, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}

    print(f"Building split '{name}' ({len(records)} records) ...")
    data = segment_records(records, data_root, cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        x=data["x"],
        y=data["y"],
        record_id=data["record_id"],
        records=data["records"].astype("U8"),
    )
    print(f"  cached -> {path}  ({len(data['y'])} beats)")
    return data
