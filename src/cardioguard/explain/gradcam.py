"""1-D Grad-CAM for beat classification.

The point of the audit: a model can hit high accuracy by latching onto
recording artefacts (a record-specific baseline offset, a lead-placement quirk)
rather than QRS morphology. Grad-CAM over the last conv block gives a per-sample
saliency curve; :func:`qrs_mass_ratio` turns it into a single number — how much
of the model's attention falls inside the QRS window it is supposed to be
reading.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from cardioguard.config import load_config
from cardioguard.data.aami import AAMI_CLASSES
from cardioguard.engine import get_device
from cardioguard.evaluate import load_checkpoint, make_test_dataset


class GradCAM1D:
    """Grad-CAM for 1-D CNNs.

    Usage::

        with GradCAM1D(model, "blocks.3.conv2") as cam:
            saliency = cam(x)            # (B, T), min-max normalised per beat
    """

    def __init__(self, model: nn.Module, target_layer: str):
        self.model = model
        self.target_layer_name = target_layer
        self.layer = self._resolve(model, target_layer)
        self._activations: Optional[torch.Tensor] = None
        self._gradients: Optional[torch.Tensor] = None
        self._handles: List[torch.utils.hooks.RemovableHandle] = []

    @staticmethod
    def _resolve(model: nn.Module, name: str) -> nn.Module:
        available = [n for n, _ in model.named_modules() if n]
        if name not in available:
            raise KeyError(
                f"Layer {name!r} not found. Conv layers available: "
                f"{[n for n in available if 'conv' in n]}"
            )
        return dict(model.named_modules())[name]

    def __enter__(self) -> "GradCAM1D":
        self._handles.append(self.layer.register_forward_hook(self._save_activation))
        self._handles.append(self.layer.register_full_backward_hook(self._save_gradient))
        return self

    def __exit__(self, *exc) -> None:
        self.remove()

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def _save_activation(self, module, inp, out) -> None:
        self._activations = out.detach()

    def _save_gradient(self, module, grad_in, grad_out) -> None:
        self._gradients = grad_out[0].detach()

    def __call__(
        self, x: torch.Tensor, target_class: Optional[torch.Tensor] = None
    ) -> np.ndarray:
        """Return ``(B, T)`` saliency, min-max normalised per beat."""
        if not self._handles:
            raise RuntimeError("Use GradCAM1D as a context manager so hooks are registered.")
        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        x = x.clone().requires_grad_(True)
        logits = self.model(x)
        if target_class is None:
            target_class = logits.argmax(dim=1)
        score = logits.gather(1, target_class.view(-1, 1)).sum()
        score.backward()

        acts, grads = self._activations, self._gradients
        if acts is None or grads is None:
            raise RuntimeError("No activations captured — check the target layer name.")

        weights = grads.mean(dim=2, keepdim=True)            # (B, C, 1) GAP over time
        cam = F.relu((weights * acts).sum(dim=1, keepdim=True))  # (B, 1, T')
        cam = F.interpolate(cam, size=x.shape[-1], mode="linear", align_corners=False)
        cam = cam.squeeze(1)

        lo = cam.amin(dim=1, keepdim=True)
        hi = cam.amax(dim=1, keepdim=True)
        cam = (cam - lo) / (hi - lo + 1e-8)
        return cam.detach().cpu().numpy()


def qrs_mass_ratio(
    saliency: np.ndarray, r_index: int, half_width: int
) -> np.ndarray:
    """Fraction of Grad-CAM mass inside ``r_index ± half_width``.

    Beats are R-peak-centred, so ``r_index`` is just ``pre_samples``. A ratio
    near the window's own width fraction means the model is spreading attention
    uniformly (i.e. not reading the QRS); substantially above it means the
    saliency really is concentrated on the complex.
    """
    saliency = np.atleast_2d(np.asarray(saliency, dtype=np.float64))
    lo = max(0, r_index - half_width)
    hi = min(saliency.shape[1], r_index + half_width)
    total = saliency.sum(axis=1) + 1e-12
    return saliency[:, lo:hi].sum(axis=1) / total


def chance_mass_ratio(window: int, half_width: int) -> float:
    """What :func:`qrs_mass_ratio` would return for flat, uninformative saliency."""
    return min(1.0, (2.0 * half_width) / float(window))


def plot_examples(
    beats: np.ndarray,
    saliency: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    out_path: str | Path,
    fs: int = 360,
    title: str = "",
) -> Path:
    """Overlay saliency on the beat as a coloured trace."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    n = len(beats)
    ncols = min(4, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 2.6 * nrows), squeeze=False)

    t = np.arange(beats.shape[1]) / float(fs)
    for i in range(nrows * ncols):
        ax = axes[i // ncols][i % ncols]
        if i >= n:
            ax.axis("off")
            continue
        beat = beats[i]
        pts = np.array([t, beat]).T.reshape(-1, 1, 2)
        segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
        lc = LineCollection(segs, cmap="inferno", norm=plt.Normalize(0, 1))
        lc.set_array(saliency[i][:-1])
        lc.set_linewidth(2.0)
        ax.add_collection(lc)
        ax.set_xlim(t[0], t[-1])
        pad = 0.1 * (beat.max() - beat.min() + 1e-6)
        ax.set_ylim(beat.min() - pad, beat.max() + pad)
        ok = "OK" if y_true[i] == y_pred[i] else "MISS"
        ax.set_title(
            f"true {AAMI_CLASSES[y_true[i]]} / pred {AAMI_CLASSES[y_pred[i]]}  [{ok}]",
            fontsize=9,
        )
        ax.set_xlabel("time (s)", fontsize=8)
        ax.tick_params(labelsize=7)

    if title:
        fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def _pick_examples(y: np.ndarray, per_class: int, n_classes: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    idx: List[int] = []
    for c in range(n_classes):
        pool = np.flatnonzero(y == c)
        if len(pool) == 0:
            continue
        idx.extend(rng.choice(pool, size=min(per_class, len(pool)), replace=False).tolist())
    return np.asarray(idx, dtype=np.int64)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Grad-CAM audit of a CardioGuard checkpoint.")
    ap.add_argument("--checkpoint", default="runs/baseline/best.pt")
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--out-dir", default="runs/baseline/gradcam")
    ap.add_argument("--per-class", type=int, default=None)
    ap.add_argument("--layer", default=None)
    ap.add_argument(
        "--qrs-ms", type=float, default=60.0, help="half-width of the QRS window in ms"
    )
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)

    override = load_config(args.config, args.set) if (args.config or args.set) else None
    model, cfg, device = load_checkpoint(args.checkpoint, get_device(args.device), override)

    gcfg = cfg.get("gradcam", {})
    layer = args.layer or gcfg.get("target_layer", f"blocks.{cfg['model']['n_blocks'] - 1}.conv2")
    per_class = args.per_class or int(gcfg.get("n_examples_per_class", 8))
    n_classes = cfg["model"]["n_classes"]

    ds = make_test_dataset(cfg)
    fs = cfg["data"].get("fs", 360)
    r_index = cfg["data"]["pre_samples"]
    window = cfg["data"]["pre_samples"] + cfg["data"]["post_samples"]
    half_width = int(round(args.qrs_ms / 1000.0 * fs))

    idx = _pick_examples(ds.y, per_class, n_classes, seed=cfg.get("seed", 0))
    x = torch.from_numpy(ds.x[idx]).unsqueeze(1).to(device)
    y_true = ds.y[idx]

    with GradCAM1D(model, layer) as cam:
        with torch.no_grad():
            y_pred = model(x).argmax(1).cpu().numpy()
        saliency = cam(x)

    ratios = qrs_mass_ratio(saliency, r_index, half_width)
    chance = chance_mass_ratio(window, half_width)

    out_dir = Path(args.out_dir)
    per_class_ratio: Dict[str, float] = {}
    for c in range(n_classes):
        sel = y_true == c
        if sel.any():
            per_class_ratio[AAMI_CLASSES[c]] = float(ratios[sel].mean())
            plot_examples(
                ds.x[idx][sel],
                saliency[sel],
                y_true[sel],
                y_pred[sel],
                out_dir / f"gradcam_{AAMI_CLASSES[c]}.png",
                fs=fs,
                title=f"Grad-CAM ({layer}) — AAMI class {AAMI_CLASSES[c]}",
            )

    summary = {
        "target_layer": layer,
        "qrs_half_width_ms": args.qrs_ms,
        "qrs_mass_ratio_mean": float(ratios.mean()),
        "qrs_mass_ratio_per_class": per_class_ratio,
        "chance_level": chance,
        "concentration_vs_chance": float(ratios.mean() / chance) if chance else None,
        "n_examples": int(len(idx)),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "gradcam_summary.json").write_text(json.dumps(summary, indent=2))

    print(json.dumps(summary, indent=2))
    print(
        f"\nSaliency inside the QRS window is {summary['concentration_vs_chance']:.2f}x "
        f"what uniform attention would give. Figures + summary in {out_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
