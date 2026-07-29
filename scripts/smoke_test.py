#!/usr/bin/env python
"""End-to-end smoke test on synthetic beats — no PhysioNet download required.

Fabricates five morphology classes with a realistic MIT-BIH-like imbalance,
writes them straight into the split cache, then runs the real training,
evaluation, robustness-sweep and Grad-CAM code paths. Useful for checking an
install (or a CI run) in ~1 minute on CPU.

    python scripts/smoke_test.py --out runs/smoke
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np

from cardioguard.config import load_config, set_seed
from cardioguard.corruptions import make_transform
from cardioguard.data.dataset import BeatDataset
from cardioguard.data.segment import SegmentConfig, normalize_beats
from cardioguard.data.dataset import _cache_path

# class prevalence roughly matching MIT-BIH DS1 (N dominates ~89%)
PREVALENCE = np.array([0.890, 0.028, 0.062, 0.008, 0.012])


def _beat(kind: int, n: int, fs: int, rng: np.random.Generator) -> np.ndarray:
    """Crude but class-separable beat morphologies."""
    t = (np.arange(n) - n // 2) / float(fs)
    width = {0: 0.011, 1: 0.011, 2: 0.030, 3: 0.020, 4: 0.045}[kind]
    amp = {0: 1.0, 1: 0.95, 2: 1.35, 3: 1.15, 4: 0.6}[kind]
    qrs = amp * np.exp(-(t ** 2) / (2 * width ** 2))
    if kind == 2:  # V: wide, no preceding P wave, opposite-polarity tail
        qrs -= 0.45 * np.exp(-((t - 0.055) ** 2) / (2 * 0.030 ** 2))
    else:  # P wave present
        p_amp = {0: 0.16, 1: 0.26, 3: 0.10, 4: 0.05}[kind]
        qrs += p_amp * np.exp(-((t + 0.16) ** 2) / (2 * 0.022 ** 2))
    qrs += 0.30 * np.exp(-((t - 0.28) ** 2) / (2 * 0.045 ** 2))  # T wave
    jitter = rng.normal(scale=0.03, size=n)
    return (qrs * rng.uniform(0.85, 1.15) + jitter).astype(np.float32)


def make_split(n: int, n_records: int, cfg: dict, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    window = cfg["data"]["pre_samples"] + cfg["data"]["post_samples"]
    fs = cfg["data"]["fs"]
    y = rng.choice(5, size=n, p=PREVALENCE)
    x = np.stack([_beat(int(c), window, fs, rng) for c in y])
    x = normalize_beats(x, cfg["data"]["normalize"])
    return {
        "x": x.astype(np.float32),
        "y": y.astype(np.int64),
        "record_id": rng.integers(0, n_records, size=n).astype(np.int64),
        "records": np.asarray([f"S{i:02d}" for i in range(n_records)], dtype="U8"),
    }


def seed_cache(cfg: dict, sizes: dict) -> None:
    seg = SegmentConfig(
        pre_samples=cfg["data"]["pre_samples"],
        post_samples=cfg["data"]["post_samples"],
        lead=cfg["data"]["lead"],
        normalize=cfg["data"]["normalize"],
    )
    cache = Path(cfg["data"]["cache"])
    if cache.exists():
        shutil.rmtree(cache)
    cache.mkdir(parents=True, exist_ok=True)
    for i, (name, n) in enumerate(sizes.items()):
        d = make_split(n, n_records=6, cfg=cfg, seed=cfg["seed"] + i)
        np.savez_compressed(_cache_path(cache, name, seg), **d)
        print(f"  {name:>5}: {n:6d} synthetic beats  {np.bincount(d['y'], minlength=5).tolist()}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Synthetic end-to-end smoke test.")
    ap.add_argument("--out", default="runs/smoke")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args(argv)

    cfg = load_config(
        None,
        [
            "data.cache=runs/smoke_cache",
            "data.root=runs/smoke_cache",
            f"train.epochs={args.epochs}",
            "train.batch_size=128",
            "train.num_workers=0",
            "model.base_channels=16",
            "robustness.severities=[1, 3, 5]",
            "gradcam.n_examples_per_class=4",
        ],
    )
    set_seed(cfg["seed"])
    out = Path(args.out)

    print("[1/4] fabricating synthetic splits")
    seed_cache(cfg, {"train": 12000, "val": 3000, "test": 4000})

    print("\n[2/4] training")
    from cardioguard.train import run

    metrics = run(cfg, out, device_str=args.device)

    print("\n[3/4] robustness sweep")
    from cardioguard.engine import get_device
    from cardioguard.evaluate import load_checkpoint, make_test_dataset
    from cardioguard.robustness import sweep

    model, ck_cfg, device = load_checkpoint(out / "best.pt", get_device(args.device))
    ds = make_test_dataset(ck_cfg)
    sweep(model, ds, ck_cfg, device, ck_cfg["robustness"]["corruptions"], [1, 3, 5])

    print("\n[4/4] Grad-CAM audit")
    from cardioguard.explain.gradcam import main as gradcam_main

    gradcam_main(
        [
            "--checkpoint",
            str(out / "best.pt"),
            "--out-dir",
            str(out / "gradcam"),
            "--per-class",
            "4",
            "--device",
            args.device,
        ]
    )

    ok = metrics["macro_f1"] > 0.5
    print(f"\nsmoke test {'PASSED' if ok else 'FAILED'} (macro-F1 {metrics['macro_f1']:.3f})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
