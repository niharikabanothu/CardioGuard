"""Evaluate a trained checkpoint on the held-out DS2 patients."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence, Tuple

import torch
from torch.utils.data import DataLoader

from cardioguard.config import load_config
from cardioguard.data.dataset import BeatDataset, load_split
from cardioguard.data.interpatient import DS2
from cardioguard.data.segment import SegmentConfig
from cardioguard.engine import get_device, predict
from cardioguard.metrics import (
    compute_metrics,
    confusion,
    format_confusion,
    format_report,
    majority_baseline,
)
from cardioguard.models import build_model


def load_checkpoint(path: str | Path, device=None, cfg: dict | None = None):
    """Load a checkpoint; its embedded config wins unless one is passed in."""
    device = device or get_device()
    ck = torch.load(str(path), map_location=device, weights_only=False)
    cfg = cfg or ck["config"]
    model = build_model(cfg).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, cfg, device


def make_test_dataset(cfg: dict, rebuild: bool = False) -> BeatDataset:
    d = cfg["data"]
    seg = SegmentConfig(
        pre_samples=d["pre_samples"],
        post_samples=d["post_samples"],
        lead=d["lead"],
        normalize=d["normalize"],
    )
    te = load_split(DS2, "test", d["root"], d["cache"], seg, rebuild)
    return BeatDataset(te["x"], te["y"], te["record_id"])


def evaluate_dataset(model, dataset: BeatDataset, cfg: dict, device) -> Tuple[dict, "object"]:
    loader = DataLoader(dataset, batch_size=cfg.get("eval", {}).get("batch_size", 512))
    y_true, y_pred, _ = predict(model, loader, device)
    n_classes = cfg["model"]["n_classes"]
    return compute_metrics(y_true, y_pred, n_classes), confusion(y_true, y_pred, n_classes)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate CardioGuard on DS2.")
    ap.add_argument("--checkpoint", default="runs/baseline/best.pt")
    ap.add_argument("--config", default=None, help="override the checkpoint's config")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--out", default=None, help="write metrics JSON here")
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)

    override = load_config(args.config, args.set) if (args.config or args.set) else None
    model, cfg, device = load_checkpoint(args.checkpoint, get_device(args.device), override)

    ds = make_test_dataset(cfg)
    metrics, cm = evaluate_dataset(model, ds, cfg, device)
    base = majority_baseline(ds.y, cfg["model"]["n_classes"])

    print("=== DS2 (held-out patients) ===")
    print(format_report(metrics, cfg["model"]["n_classes"]))
    print("\nconfusion matrix")
    print(format_confusion(cm, cfg["model"]["n_classes"]))
    print(
        f"\nmajority baseline: accuracy {base['accuracy']:.4f}, macro-F1 {base['macro_f1']:.4f}"
    )

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(
            json.dumps(
                {"metrics": metrics, "confusion": cm.tolist(), "majority_baseline": base}, indent=2
            )
        )
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
