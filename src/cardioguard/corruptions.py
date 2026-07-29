"""Three clinically realistic ECG corruptions, at five severities each.

These are the artefacts that actually show up on a ward monitor:

1. ``electrode_noise``   — muscle/electrode-motion artefact (broadband + bursts)
2. ``baseline_wander``   — respiration and electrode drift (0.15-0.5 Hz)
3. ``powerline_50hz``    — mains interference at 50 Hz (+ its 100 Hz harmonic)

Severity is calibrated in SNR (dB) relative to the beat's own RMS, so the same
severity level means the same thing across records and normalisations.

Optionally, ``electrode_noise`` and ``baseline_wander`` can be driven by real
NSTDB noise recordings instead of synthetic ones — see :func:`nstdb_noise`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, Optional

import numpy as np

#: Target SNR in dB for severities 1..5 (lower dB = more corruption).
SNR_DB_BY_SEVERITY: Dict[int, float] = {1: 24.0, 2: 18.0, 3: 12.0, 4: 6.0, 5: 0.0}


def _rms(x: np.ndarray, eps: float = 1e-12) -> float:
    return float(np.sqrt(np.mean(np.square(x))) + eps)


def _scale_to_snr(signal: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    """Rescale ``noise`` so that ``signal`` sits at ``snr_db`` above it."""
    target = _rms(signal) / (10.0 ** (snr_db / 20.0))
    return noise * (target / _rms(noise))


def electrode_noise(
    x: np.ndarray, severity: int = 3, fs: int = 360, rng: Optional[np.random.Generator] = None
) -> np.ndarray:
    """Muscle / electrode-motion artefact: broadband noise plus short bursts."""
    rng = rng or np.random.default_rng()
    n = x.shape[-1]
    base = rng.standard_normal(n)
    # a couple of higher-amplitude bursts, as when a lead is tugged
    n_bursts = int(rng.integers(1, 3))
    burst = np.zeros(n)
    for _ in range(n_bursts):
        width = int(rng.integers(max(2, n // 20), max(3, n // 6)))
        start = int(rng.integers(0, max(1, n - width)))
        env = np.hanning(width)
        burst[start : start + width] += env * rng.standard_normal(width) * 2.5
    noise = base + burst
    return x + _scale_to_snr(x, noise, SNR_DB_BY_SEVERITY[int(severity)])


def baseline_wander(
    x: np.ndarray, severity: int = 3, fs: int = 360, rng: Optional[np.random.Generator] = None
) -> np.ndarray:
    """Low-frequency drift from respiration and electrode movement."""
    rng = rng or np.random.default_rng()
    n = x.shape[-1]
    t = np.arange(n) / float(fs)
    wander = np.zeros(n)
    for _ in range(3):
        f = float(rng.uniform(0.15, 0.5))          # respiration band
        phase = float(rng.uniform(0, 2 * np.pi))
        wander += rng.uniform(0.5, 1.0) * np.sin(2 * np.pi * f * t + phase)
    wander += np.linspace(0, float(rng.uniform(-1, 1)), n)  # slow DC drift
    return x + _scale_to_snr(x, wander, SNR_DB_BY_SEVERITY[int(severity)])


def powerline_50hz(
    x: np.ndarray, severity: int = 3, fs: int = 360, rng: Optional[np.random.Generator] = None
) -> np.ndarray:
    """Mains interference at 50 Hz with a weaker 100 Hz harmonic."""
    rng = rng or np.random.default_rng()
    n = x.shape[-1]
    t = np.arange(n) / float(fs)
    phase = float(rng.uniform(0, 2 * np.pi))
    hum = np.sin(2 * np.pi * 50.0 * t + phase)
    hum += 0.3 * np.sin(2 * np.pi * 100.0 * t + phase * 1.7)
    return x + _scale_to_snr(x, hum, SNR_DB_BY_SEVERITY[int(severity)])


def powerline_60hz(
    x: np.ndarray, severity: int = 3, fs: int = 360, rng: Optional[np.random.Generator] = None
) -> np.ndarray:
    """North-American mains variant, for completeness."""
    rng = rng or np.random.default_rng()
    n = x.shape[-1]
    t = np.arange(n) / float(fs)
    phase = float(rng.uniform(0, 2 * np.pi))
    hum = np.sin(2 * np.pi * 60.0 * t + phase) + 0.3 * np.sin(2 * np.pi * 120.0 * t + phase)
    return x + _scale_to_snr(x, hum, SNR_DB_BY_SEVERITY[int(severity)])


CORRUPTIONS: Dict[str, Callable[..., np.ndarray]] = {
    "electrode_noise": electrode_noise,
    "baseline_wander": baseline_wander,
    "powerline_50hz": powerline_50hz,
    "powerline_60hz": powerline_60hz,
}


def make_transform(
    name: str, severity: int, fs: int = 360, seed: int = 0
) -> Callable[[np.ndarray], np.ndarray]:
    """Build a deterministic per-beat transform for a corruption sweep."""
    if name not in CORRUPTIONS:
        raise KeyError(f"Unknown corruption {name!r}; choose from {sorted(CORRUPTIONS)}")
    fn = CORRUPTIONS[name]
    rng = np.random.default_rng(seed)

    def _t(beat: np.ndarray) -> np.ndarray:
        return fn(np.asarray(beat, dtype=np.float32), severity=severity, fs=fs, rng=rng)

    return _t


def nstdb_noise(kind: str, root: str | Path, lead: int = 0) -> np.ndarray:
    """Load a real NSTDB noise recording ('em', 'bw' or 'ma') as a 1-D array.

    Use this to repeat the sweep with recorded rather than synthetic artefact;
    the conclusions in the README are reported for both.
    """
    import wfdb

    rec = wfdb.rdrecord(str(Path(root) / kind))
    return np.asarray(rec.p_signal)[:, lead].astype(np.float32)


def make_nstdb_transform(
    kind: str, root: str | Path, severity: int, seed: int = 0
) -> Callable[[np.ndarray], np.ndarray]:
    """Additive corruption using a random window of a real NSTDB record."""
    noise = nstdb_noise(kind, root)
    rng = np.random.default_rng(seed)
    snr_db = SNR_DB_BY_SEVERITY[int(severity)]

    def _t(beat: np.ndarray) -> np.ndarray:
        beat = np.asarray(beat, dtype=np.float32)
        n = beat.shape[-1]
        start = int(rng.integers(0, max(1, len(noise) - n)))
        seg = noise[start : start + n]
        if len(seg) < n:  # wrap around at the tail of the record
            seg = np.pad(seg, (0, n - len(seg)), mode="wrap")
        return beat + _scale_to_snr(beat, seg, snr_db)

    return _t
