"""Turn raw MIT-BIH records into fixed-length, R-peak-centred single-lead beats."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from cardioguard.data.aami import symbol_to_index


@dataclass
class SegmentConfig:
    pre_samples: int = 128
    post_samples: int = 128
    lead: int = 0
    normalize: str = "zscore"

    @property
    def window(self) -> int:
        return self.pre_samples + self.post_samples


def normalize_beats(x: np.ndarray, mode: str = "zscore", eps: float = 1e-8) -> np.ndarray:
    """Per-beat normalisation. Done per beat so amplitude offsets between
    records/leads do not become a shortcut feature."""
    if mode == "none":
        return x
    x = x.astype(np.float32, copy=False)
    if mode == "zscore":
        mu = x.mean(axis=-1, keepdims=True)
        sd = x.std(axis=-1, keepdims=True)
        return (x - mu) / (sd + eps)
    if mode == "minmax":
        lo = x.min(axis=-1, keepdims=True)
        hi = x.max(axis=-1, keepdims=True)
        return (x - lo) / (hi - lo + eps)
    raise ValueError(f"Unknown normalize mode: {mode!r}")


def _pick_lead(sig: np.ndarray, sig_names: Sequence[str], lead: int) -> np.ndarray:
    """Prefer MLII when present; otherwise fall back to the requested index.

    A handful of MIT-BIH records (e.g. 102, 104) do not carry MLII, so blindly
    indexing column 0 would silently mix lead types across the dataset.
    """
    names = [str(n).strip().upper() for n in sig_names]
    if lead == 0 and "MLII" in names:
        return sig[:, names.index("MLII")]
    return sig[:, min(lead, sig.shape[1] - 1)]


def segment_record(
    record: str,
    root: str | Path,
    cfg: SegmentConfig,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Segment one record.

    Returns ``(beats, labels, r_peaks)`` where ``beats`` has shape
    ``(n_beats, window)``. Beats whose window falls off either end of the
    recording are dropped rather than zero-padded.
    """
    import wfdb

    path = str(Path(root) / record)
    rec = wfdb.rdrecord(path)
    ann = wfdb.rdann(path, "atr")

    signal = _pick_lead(np.asarray(rec.p_signal), rec.sig_name, cfg.lead)
    n = signal.shape[0]

    beats: List[np.ndarray] = []
    labels: List[int] = []
    peaks: List[int] = []

    for sample, symbol in zip(ann.sample, ann.symbol):
        label = symbol_to_index(symbol)
        if label is None:
            continue  # rhythm/quality annotation, not a beat
        start = int(sample) - cfg.pre_samples
        stop = int(sample) + cfg.post_samples
        if start < 0 or stop > n:
            continue
        beats.append(signal[start:stop])
        labels.append(label)
        peaks.append(int(sample))

    if not beats:
        return (
            np.zeros((0, cfg.window), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
            np.zeros((0,), dtype=np.int64),
        )

    x = np.stack(beats).astype(np.float32)
    x = normalize_beats(x, cfg.normalize)
    return x, np.asarray(labels, dtype=np.int64), np.asarray(peaks, dtype=np.int64)


def segment_records(
    records: Sequence[str],
    root: str | Path,
    cfg: SegmentConfig,
    verbose: bool = True,
) -> Dict[str, np.ndarray]:
    """Segment many records into flat arrays plus a per-beat record id."""
    xs, ys, rid = [], [], []
    for i, rec in enumerate(records):
        x, y, _ = segment_record(rec, root, cfg)
        xs.append(x)
        ys.append(y)
        rid.append(np.full(len(y), i, dtype=np.int64))
        if verbose:
            print(f"  {rec}: {len(y):6d} beats")
    return {
        "x": np.concatenate(xs) if xs else np.zeros((0, cfg.window), np.float32),
        "y": np.concatenate(ys) if ys else np.zeros((0,), np.int64),
        "record_id": np.concatenate(rid) if rid else np.zeros((0,), np.int64),
        "records": np.asarray(list(records)),
    }
