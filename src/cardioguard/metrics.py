"""Metrics that survive a 90% majority class."""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
from sklearn.metrics import (
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from cardioguard.data.aami import AAMI_CLASSES


def compute_metrics(
    y_true: Sequence[int], y_pred: Sequence[int], n_classes: int = 5
) -> Dict[str, float]:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    labels = list(range(n_classes))

    p, r, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    out: Dict[str, float] = {
        "accuracy": float((y_true == y_pred).mean()) if len(y_true) else 0.0,
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)) if len(y_true) else 0.0,
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(
            f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)
        ),
        "kappa": float(cohen_kappa_score(y_true, y_pred)) if len(y_true) else 0.0,
    }
    for i, c in enumerate(AAMI_CLASSES[:n_classes]):
        out[f"precision_{c}"] = float(p[i])
        out[f"recall_{c}"] = float(r[i])
        out[f"f1_{c}"] = float(f1[i])
        out[f"support_{c}"] = int(sup[i])
    return out


def majority_baseline(y_true: Sequence[int], n_classes: int = 5) -> Dict[str, float]:
    """What a model that always predicts the most common class would score.

    Reported alongside every result so a 90%+ accuracy number can be read
    against the number it has to beat to mean anything.
    """
    y_true = np.asarray(y_true)
    if len(y_true) == 0:
        return {"accuracy": 0.0, "macro_f1": 0.0}
    majority = int(np.bincount(y_true, minlength=n_classes).argmax())
    y_pred = np.full_like(y_true, majority)
    m = compute_metrics(y_true, y_pred, n_classes)
    return {"accuracy": m["accuracy"], "macro_f1": m["macro_f1"], "class": majority}


def confusion(y_true: Sequence[int], y_pred: Sequence[int], n_classes: int = 5) -> np.ndarray:
    return confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))


def format_report(metrics: Dict[str, float], n_classes: int = 5) -> str:
    lines = [
        f"accuracy           {metrics['accuracy']:.4f}",
        f"balanced accuracy  {metrics['balanced_accuracy']:.4f}",
        f"macro-F1           {metrics['macro_f1']:.4f}   <-- headline metric",
        f"weighted-F1        {metrics['weighted_f1']:.4f}",
        f"Cohen's kappa      {metrics['kappa']:.4f}",
        "",
        f"{'class':>5} {'prec':>8} {'recall':>8} {'F1':>8} {'support':>9}",
    ]
    for c in AAMI_CLASSES[:n_classes]:
        lines.append(
            f"{c:>5} {metrics[f'precision_{c}']:8.4f} {metrics[f'recall_{c}']:8.4f} "
            f"{metrics[f'f1_{c}']:8.4f} {metrics[f'support_{c}']:9d}"
        )
    return "\n".join(lines)


def format_confusion(cm: np.ndarray, n_classes: int = 5) -> str:
    names = AAMI_CLASSES[:n_classes]
    head = "true\\pred " + " ".join(f"{c:>8}" for c in names)
    rows = [head, "-" * len(head)]
    for i, c in enumerate(names):
        rows.append(f"{c:>9} " + " ".join(f"{v:8d}" for v in cm[i]))
    return "\n".join(rows)
