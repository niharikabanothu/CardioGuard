import numpy as np
import pytest

from cardioguard.data.segment import SegmentConfig, normalize_beats, _pick_lead


def test_window_size():
    cfg = SegmentConfig(pre_samples=100, post_samples=156)
    assert cfg.window == 256


def test_zscore_normalisation_is_per_beat():
    x = np.stack([np.arange(10) * 3.0 + 100, np.arange(10) * 0.1 - 5])
    out = normalize_beats(x, "zscore")
    assert np.allclose(out.mean(axis=1), 0, atol=1e-5)
    assert np.allclose(out.std(axis=1), 1, atol=1e-5)


def test_minmax_normalisation_range():
    x = np.random.default_rng(0).normal(size=(4, 32))
    out = normalize_beats(x, "minmax")
    assert np.allclose(out.min(axis=1), 0, atol=1e-6)
    assert np.allclose(out.max(axis=1), 1, atol=1e-6)


def test_normalize_none_is_identity_and_unknown_raises():
    x = np.random.default_rng(0).normal(size=(2, 8))
    assert np.allclose(normalize_beats(x, "none"), x)
    with pytest.raises(ValueError):
        normalize_beats(x, "bogus")


def test_flat_beat_does_not_produce_nans():
    x = np.zeros((1, 16))
    assert np.isfinite(normalize_beats(x, "zscore")).all()
    assert np.isfinite(normalize_beats(x, "minmax")).all()


def test_pick_lead_prefers_mlii_regardless_of_column_order():
    sig = np.stack([np.zeros(10), np.ones(10)], axis=1)
    assert _pick_lead(sig, ["V5", "MLII"], lead=0).mean() == 1.0
    assert _pick_lead(sig, ["MLII", "V1"], lead=0).mean() == 0.0


def test_pick_lead_falls_back_when_mlii_absent():
    sig = np.stack([np.zeros(10), np.ones(10)], axis=1)
    out = _pick_lead(sig, ["V5", "V2"], lead=0)
    assert out.shape == (10,)
    # requesting an out-of-range lead clamps instead of raising
    assert _pick_lead(sig, ["V5", "V2"], lead=7).mean() == 1.0
