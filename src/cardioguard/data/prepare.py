"""One-shot data preparation: download -> segment -> cache DS1/val/DS2."""

from __future__ import annotations

import argparse
from typing import Sequence

import numpy as np

from cardioguard.config import load_config
from cardioguard.data.aami import AAMI_CLASSES
from cardioguard.data.dataset import load_split
from cardioguard.data.download import download_mitdb
from cardioguard.data.interpatient import DS2, assert_disjoint, split_ds1_train_val
from cardioguard.data.segment import SegmentConfig


def build_all(cfg: dict, rebuild: bool = False) -> dict:
    d = cfg["data"]
    seg = SegmentConfig(
        pre_samples=d["pre_samples"],
        post_samples=d["post_samples"],
        lead=d["lead"],
        normalize=d["normalize"],
    )
    train_recs, val_recs = split_ds1_train_val(d["val_fraction"], cfg["seed"])
    assert_disjoint(train_recs + val_recs, DS2)

    splits = {
        "train": load_split(train_recs, "train", d["root"], d["cache"], seg, rebuild),
        "val": load_split(val_recs, "val", d["root"], d["cache"], seg, rebuild),
        "test": load_split(DS2, "test", d["root"], d["cache"], seg, rebuild),
    }
    return splits


def print_distribution(splits: dict) -> None:
    header = f"{'split':>6} | " + " | ".join(f"{c:>7}" for c in AAMI_CLASSES) + " |   total"
    print("\n" + header)
    print("-" * len(header))
    for name, s in splits.items():
        counts = np.bincount(s["y"], minlength=5)
        row = f"{name:>6} | " + " | ".join(f"{c:7d}" for c in counts) + f" | {counts.sum():7d}"
        print(row)
    tr = np.bincount(splits["train"]["y"], minlength=5)
    if tr.sum():
        print(f"\nmajority-class share (train): {tr.max() / tr.sum():.1%}")
        nz = tr[tr > 0]
        print(f"imbalance ratio (max/min non-zero): {nz.max() / nz.min():.0f}:1")


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Prepare MIT-BIH beats for CardioGuard.")
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", nargs="*", default=[], help="config overrides, e.g. data.lead=1")
    ap.add_argument("--rebuild", action="store_true", help="ignore existing cache")
    ap.add_argument("--skip-download", action="store_true")
    args = ap.parse_args(argv)

    cfg = load_config(args.config, args.set)
    if not args.skip_download:
        download_mitdb(cfg["data"]["root"])
    splits = build_all(cfg, rebuild=args.rebuild)
    print_distribution(splits)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
