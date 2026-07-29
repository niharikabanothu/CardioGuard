"""Sweep the three clinical corruptions across severities and report degradation.

Everything is measured against the clean DS2 score, so the headline number is
not "how good is the model" but "how much of it survives a noisy lead".
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Sequence

from cardioguard.config import load_config
from cardioguard.corruptions import CORRUPTIONS, SNR_DB_BY_SEVERITY, make_transform
from cardioguard.engine import get_device
from cardioguard.evaluate import evaluate_dataset, load_checkpoint, make_test_dataset


def sweep(
    model,
    dataset,
    cfg: dict,
    device,
    corruptions: Sequence[str],
    severities: Sequence[int],
    seed: int = 0,
) -> Dict[str, object]:
    fs = cfg["data"].get("fs", 360)
    clean, _ = evaluate_dataset(model, dataset, cfg, device)
    print(
        f"clean DS2: accuracy {clean['accuracy']:.4f}  macro-F1 {clean['macro_f1']:.4f}\n"
    )

    rows: List[dict] = []
    for name in corruptions:
        if name not in CORRUPTIONS:
            raise KeyError(f"Unknown corruption {name!r}")
        for sev in severities:
            tf = make_transform(name, sev, fs=fs, seed=seed + sev)
            m, _ = evaluate_dataset(model, dataset.with_transform(tf), cfg, device)
            row = {
                "corruption": name,
                "severity": int(sev),
                "snr_db": SNR_DB_BY_SEVERITY[int(sev)],
                "accuracy": m["accuracy"],
                "macro_f1": m["macro_f1"],
                "delta_accuracy": m["accuracy"] - clean["accuracy"],
                "delta_macro_f1": m["macro_f1"] - clean["macro_f1"],
                "per_class_f1": {k[3:]: v for k, v in m.items() if k.startswith("f1_")},
            }
            rows.append(row)
            print(
                f"{name:>16} sev {sev} ({row['snr_db']:>4.0f} dB) | "
                f"acc {m['accuracy']:.4f} ({row['delta_accuracy']:+.4f}) | "
                f"macro-F1 {m['macro_f1']:.4f} ({row['delta_macro_f1']:+.4f})"
            )

    summary = {}
    for name in corruptions:
        sub = [r for r in rows if r["corruption"] == name]
        summary[name] = {
            "mean_macro_f1": sum(r["macro_f1"] for r in sub) / len(sub),
            "worst_macro_f1": min(r["macro_f1"] for r in sub),
            "mean_drop": sum(r["delta_macro_f1"] for r in sub) / len(sub),
        }
    return {"clean": clean, "rows": rows, "summary": summary}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Corruption robustness sweep on DS2.")
    ap.add_argument("--checkpoint", default="runs/baseline/best.pt")
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--corruptions", nargs="*", default=None)
    ap.add_argument("--severities", nargs="*", type=int, default=None)
    ap.add_argument("--out", default="runs/baseline/robustness.json")
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)

    override = load_config(args.config, args.set) if (args.config or args.set) else None
    model, cfg, device = load_checkpoint(args.checkpoint, get_device(args.device), override)

    rcfg = cfg.get("robustness", {})
    corruptions = args.corruptions or rcfg.get("corruptions", list(CORRUPTIONS))
    severities = args.severities or rcfg.get("severities", [1, 2, 3, 4, 5])

    ds = make_test_dataset(cfg)
    result = sweep(model, ds, cfg, device, corruptions, severities, seed=cfg.get("seed", 0))

    print("\n=== summary (mean over severities) ===")
    for name, s in result["summary"].items():
        print(
            f"{name:>16} | mean macro-F1 {s['mean_macro_f1']:.4f} | "
            f"worst {s['worst_macro_f1']:.4f} | mean drop {s['mean_drop']:+.4f}"
        )

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2))
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
