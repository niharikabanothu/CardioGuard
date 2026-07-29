import numpy as np

from cardioguard.metrics import compute_metrics, confusion, majority_baseline


def imbalanced_labels(n=10000, seed=0):
    rng = np.random.default_rng(seed)
    # roughly the MIT-BIH DS2 shape: N dominates at ~90%
    p = [0.90, 0.03, 0.055, 0.005, 0.01]
    return rng.choice(5, size=n, p=p)


def test_degenerate_predictor_has_high_accuracy_but_low_macro_f1():
    """The exact failure mode the project exists to catch."""
    y = imbalanced_labels()
    y_pred = np.zeros_like(y)  # always predict N
    m = compute_metrics(y, y_pred)
    assert m["accuracy"] > 0.88
    assert m["macro_f1"] < 0.25
    assert m["balanced_accuracy"] < 0.25


def test_majority_baseline_matches_degenerate_predictor():
    y = imbalanced_labels()
    base = majority_baseline(y)
    m = compute_metrics(y, np.zeros_like(y))
    assert np.isclose(base["accuracy"], m["accuracy"])
    assert np.isclose(base["macro_f1"], m["macro_f1"])
    assert base["class"] == 0


def test_perfect_predictor():
    y = imbalanced_labels()
    m = compute_metrics(y, y.copy())
    assert np.isclose(m["accuracy"], 1.0)
    assert np.isclose(m["macro_f1"], 1.0)
    assert np.isclose(m["kappa"], 1.0)


def test_supports_sum_to_dataset_size():
    y = imbalanced_labels(n=500)
    m = compute_metrics(y, y.copy())
    total = sum(m[f"support_{c}"] for c in ["N", "S", "V", "F", "Q"])
    assert total == len(y)


def test_confusion_matrix_shape_and_totals():
    y = imbalanced_labels(n=500)
    cm = confusion(y, np.zeros_like(y))
    assert cm.shape == (5, 5)
    assert cm.sum() == len(y)
    assert cm[:, 1:].sum() == 0  # everything predicted as class 0
