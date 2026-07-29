"""Train the 1-D CNN on DS1, select on a patient-disjoint validation split."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

from cardioguard.config import load_config, set_seed
from cardioguard.data.dataset import BeatDataset, load_split
from cardioguard.data.interpatient import DS2, assert_disjoint, split_ds1_train_val
from cardioguard.data.segment import SegmentConfig
from cardioguard.engine import get_device, predict, train_one_epoch
from cardioguard.losses import build_loss
from cardioguard.metrics import compute_metrics, format_report, majority_baseline
from cardioguard.models import build_model
from cardioguard.models.cnn1d import count_parameters
from cardioguard.sampling import balanced_sampler


def build_datasets(cfg: dict, rebuild: bool = False):
    d = cfg["data"]
    seg = SegmentConfig(
        pre_samples=d["pre_samples"],
        post_samples=d["post_samples"],
        lead=d["lead"],
        normalize=d["normalize"],
    )
    train_recs, val_recs = split_ds1_train_val(d["val_fraction"], cfg["seed"])
    assert_disjoint(train_recs + val_recs, DS2)
    assert_disjoint(train_recs, val_recs)

    tr = load_split(train_recs, "train", d["root"], d["cache"], seg, rebuild)
    va = load_split(val_recs, "val", d["root"], d["cache"], seg, rebuild)
    te = load_split(DS2, "test", d["root"], d["cache"], seg, rebuild)
    return (
        BeatDataset(tr["x"], tr["y"], tr["record_id"]),
        BeatDataset(va["x"], va["y"], va["record_id"]),
        BeatDataset(te["x"], te["y"], te["record_id"]),
    )


def build_loaders(cfg: dict, train_ds, val_ds, test_ds):
    t = cfg["train"]
    sampler = None
    if t.get("sampler", "balanced") == "balanced":
        sampler = balanced_sampler(train_ds.y, n_classes=cfg["model"]["n_classes"])
    train_loader = DataLoader(
        train_ds,
        batch_size=t["batch_size"],
        sampler=sampler,
        shuffle=sampler is None,
        num_workers=t.get("num_workers", 0),
        drop_last=False,
    )
    eval_bs = cfg.get("eval", {}).get("batch_size", t["batch_size"])
    val_loader = DataLoader(val_ds, batch_size=eval_bs, num_workers=t.get("num_workers", 0))
    test_loader = DataLoader(test_ds, batch_size=eval_bs, num_workers=t.get("num_workers", 0))
    return train_loader, val_loader, test_loader


def run(cfg: dict, out_dir: Path, rebuild: bool = False, device_str: str | None = None) -> dict:
    set_seed(cfg["seed"])
    device = get_device(device_str)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_ds, val_ds, test_ds = build_datasets(cfg, rebuild)
    print(f"train {len(train_ds):>7} beats  {train_ds.class_counts.tolist()}")
    print(f"val   {len(val_ds):>7} beats  {val_ds.class_counts.tolist()}")
    print(f"test  {len(test_ds):>7} beats  {test_ds.class_counts.tolist()}")

    base = majority_baseline(test_ds.y)
    print(
        f"\nmajority-class baseline on DS2: accuracy {base['accuracy']:.4f}, "
        f"macro-F1 {base['macro_f1']:.4f}  (this is the bar accuracy has to clear)"
    )

    train_loader, val_loader, test_loader = build_loaders(cfg, train_ds, val_ds, test_ds)

    model = build_model(cfg).to(device)
    print(f"\nmodel: {count_parameters(model):,} trainable parameters on {device}")

    criterion = build_loss(cfg, train_ds.class_counts).to(device)
    t = cfg["train"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=t["lr"],
        epochs=t["epochs"],
        steps_per_epoch=max(1, len(train_loader)),
    )

    monitor = t.get("monitor", "macro_f1")
    patience = int(t.get("early_stop_patience", 8))
    best, best_epoch, history = -np.inf, -1, []
    ckpt = out_dir / "best.pt"

    for epoch in range(t["epochs"]):
        t0 = time.time()
        loss = train_one_epoch(model, train_loader, criterion, optimizer, device, scheduler)
        y_true, y_pred, _ = predict(model, val_loader, device)
        m = compute_metrics(y_true, y_pred, cfg["model"]["n_classes"])
        history.append({"epoch": epoch, "train_loss": loss, **m})
        print(
            f"epoch {epoch:3d} | loss {loss:.4f} | val acc {m['accuracy']:.4f} | "
            f"val macro-F1 {m['macro_f1']:.4f} | {time.time() - t0:.1f}s"
        )
        if m[monitor] > best:
            best, best_epoch = m[monitor], epoch
            torch.save(
                {"model": model.state_dict(), "config": cfg, "epoch": epoch, monitor: best}, ckpt
            )
            print(f"          new best {monitor} {best:.4f} -> {ckpt}")
        elif epoch - best_epoch >= patience:
            print(f"early stop: no {monitor} improvement for {patience} epochs")
            break

    model.load_state_dict(torch.load(ckpt, map_location=device)["model"])
    y_true, y_pred, probs = predict(model, test_loader, device)
    test_m = compute_metrics(y_true, y_pred, cfg["model"]["n_classes"])

    print("\n=== DS2 (held-out patients) ===")
    print(format_report(test_m, cfg["model"]["n_classes"]))
    print(
        f"\nvs majority baseline: accuracy {base['accuracy']:.4f} -> {test_m['accuracy']:.4f}, "
        f"macro-F1 {base['macro_f1']:.4f} -> {test_m['macro_f1']:.4f}"
    )

    (out_dir / "history.json").write_text(json.dumps(history, indent=2))
    (out_dir / "test_metrics.json").write_text(
        json.dumps({"test": test_m, "majority_baseline": base}, indent=2)
    )
    np.savez_compressed(out_dir / "test_predictions.npz", y_true=y_true, y_pred=y_pred, probs=probs)
    print(f"\nartifacts written to {out_dir}")
    return test_m


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train CardioGuard on MIT-BIH DS1.")
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", nargs="*", default=[], help="overrides, e.g. train.epochs=5")
    ap.add_argument("--out", default="runs/baseline")
    ap.add_argument("--device", default=None)
    ap.add_argument("--rebuild", action="store_true")
    args = ap.parse_args(argv)

    cfg = load_config(args.config, args.set)
    run(cfg, Path(args.out), rebuild=args.rebuild, device_str=args.device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
