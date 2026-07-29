"""Inter-patient (de Chazal) DS1/DS2 record split for MIT-BIH.

This is the split that makes the benchmark honest: no patient contributes
beats to both training and test. Intra-patient (random beat-level) splits leak
subject-specific morphology and inflate accuracy by a wide margin, which is why
they are not offered here at all.

Reference: de Chazal, O'Dwyer & Reilly (2004), "Automatic classification of
heartbeats using ECG morphology and heartbeat interval features", IEEE TBME.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

#: Records with paced beats, excluded per AAMI EC57.
PACED_RECORDS: List[str] = ["102", "104", "107", "217"]

#: Training records.
DS1: List[str] = [
    "101", "106", "108", "109", "112", "114", "115", "116", "118", "119",
    "122", "124", "201", "203", "205", "207", "208", "209", "215", "220",
    "223", "230",
]

#: Held-out test records (never seen during training or model selection).
DS2: List[str] = [
    "100", "103", "105", "111", "113", "117", "121", "123", "200", "202",
    "210", "212", "213", "214", "219", "221", "222", "228", "231", "232",
    "233", "234",
]

ALL_RECORDS: List[str] = sorted(DS1 + DS2 + PACED_RECORDS)


def split_ds1_train_val(
    val_fraction: float = 0.15, seed: int = 1337
) -> Tuple[List[str], List[str]]:
    """Carve a validation set out of DS1 **by patient**, not by beat.

    Keeping the split at the record level means early stopping and threshold
    choices are never tuned on a patient the model also trained on.
    """
    import random

    if not 0.0 <= val_fraction < 1.0:
        raise ValueError("val_fraction must be in [0, 1)")
    rng = random.Random(seed)
    records = sorted(DS1)
    rng.shuffle(records)
    n_val = max(1, int(round(val_fraction * len(records)))) if val_fraction > 0 else 0
    val = sorted(records[:n_val])
    train = sorted(records[n_val:])
    return train, val


def assert_disjoint(train: Sequence[str], test: Sequence[str]) -> None:
    """Raise if any record appears in both sets (guards against silent leakage)."""
    overlap = set(train) & set(test)
    if overlap:
        raise AssertionError(f"Patient leakage: records in both splits: {sorted(overlap)}")
