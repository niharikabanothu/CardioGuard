import numpy as np
import pytest

from cardioguard.corruptions import (
    CORRUPTIONS,
    SNR_DB_BY_SEVERITY,
    make_transform,
)


def synthetic_beat(n=256, fs=360):
    t = np.arange(n) / fs
    qrs = np.exp(-((t - t[n // 2]) ** 2) / (2 * 0.012 ** 2))
    return (qrs - qrs.mean()).astype(np.float32)


@pytest.mark.parametrize("name", ["electrode_noise", "baseline_wander", "powerline_50hz"])
def test_shape_and_dtype_preserved(name):
    x = synthetic_beat()
    out = make_transform(name, 3, fs=360, seed=0)(x)
    assert out.shape == x.shape
    assert np.isfinite(out).all()


@pytest.mark.parametrize("name", ["electrode_noise", "baseline_wander", "powerline_50hz"])
def test_severity_is_monotonic_in_added_energy(name):
    x = synthetic_beat()
    energies = []
    for sev in [1, 2, 3, 4, 5]:
        # average several draws: the corruptions are stochastic by design
        e = np.mean(
            [
                np.mean((make_transform(name, sev, seed=s)(x) - x) ** 2)
                for s in range(8)
            ]
        )
        energies.append(e)
    assert all(a < b for a, b in zip(energies, energies[1:])), energies


def test_snr_calibration_is_close_to_target():
    x = synthetic_beat()
    for sev, snr_db in SNR_DB_BY_SEVERITY.items():
        noise = make_transform("powerline_50hz", sev, seed=1)(x) - x
        measured = 20 * np.log10(np.sqrt((x ** 2).mean()) / np.sqrt((noise ** 2).mean()))
        assert abs(measured - snr_db) < 0.5


def test_powerline_energy_sits_at_50hz():
    fs, n = 360, 1024
    x = np.zeros(n, dtype=np.float32) + synthetic_beat(n, fs)
    out = make_transform("powerline_50hz", 5, fs=fs, seed=0)(x)
    spec = np.abs(np.fft.rfft(out - x))
    freqs = np.fft.rfftfreq(n, 1 / fs)
    assert abs(freqs[spec.argmax()] - 50.0) < 1.0


def test_baseline_wander_is_low_frequency():
    fs, n = 360, 1024
    x = synthetic_beat(n, fs)
    out = make_transform("baseline_wander", 5, fs=fs, seed=0)(x)
    spec = np.abs(np.fft.rfft(out - x))
    freqs = np.fft.rfftfreq(n, 1 / fs)
    assert freqs[spec.argmax()] < 2.0


def test_unknown_corruption_raises():
    with pytest.raises(KeyError):
        make_transform("cosmic_rays", 1)
    assert {"electrode_noise", "baseline_wander", "powerline_50hz"} <= set(CORRUPTIONS)
