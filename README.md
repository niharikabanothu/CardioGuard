# CardioGuard

**Robustness & explainability audit of ECG arrhythmia detection.**

A 1-D CNN that classifies the five ANSI/AAMI EC57 beat classes from **single-lead** ECG on the MIT-BIH Arrhythmia Database — built specifically to test the three things that make published ECG accuracy numbers hard to trust:

1. **Does it hold up across patients?** Training and test sets are the de Chazal **inter-patient DS1/DS2** split. No patient contributes beats to both. Intra-patient (random beat-level) splitting isn't offered as an option, because it leaks subject-specific morphology and inflates accuracy.
2. **Does the headline metric mean anything?** ~90% of MIT-BIH beats are class N, so a model that predicts "normal" for everything already scores ~90% accuracy. Every result here is reported as **macro-F1 against that majority-class baseline**, with the baseline printed next to it.
3. **Is it reading the ECG, or the recording?** Three clinical corruptions are swept at five calibrated severities, and 1-D Grad-CAM checks that saliency concentrates on the **QRS complex** rather than on artefacts.

---

## Why this repo exists

Beat-level arrhythmia classifiers routinely report >99% accuracy. Most of that number is an artefact of two choices: splitting beats randomly (so the test set contains beats from patients seen in training) and reporting accuracy on a dataset where one class is 90% of the data. CardioGuard removes both crutches and then asks whether anything is left.

The scaffolding for the honest evaluation *is* the contribution — the model itself is deliberately small (~0.5M parameters) and unremarkable.

---

## Method

### Data

| | |
|---|---|
| Source | MIT-BIH Arrhythmia Database (PhysioNet, 48 records, 360 Hz) |
| Lead | Single lead — MLII where available, with an explicit fallback (records 102/104 lack MLII) |
| Beats | R-peak-centred windows of 256 samples (128 pre / 128 post ≈ 0.71 s) |
| Labels | 15 MIT-BIH annotation symbols collapsed to 5 AAMI classes — N, S, V, F, Q |
| Excluded | Paced records 102, 104, 107, 217 (per AAMI EC57) |
| Normalisation | Per-beat z-score, so record-level amplitude offsets can't become a shortcut feature |

### Splits

```
DS1 (train)   101 106 108 109 112 114 115 116 118 119 122 124
              201 203 205 207 208 209 215 220 223 230
DS2 (test)    100 103 105 111 113 117 121 123 200 202 210 212
              213 214 219 221 222 228 231 232 233 234
```

Validation is carved out of DS1 **by record**, never by beat, so early stopping is never tuned on a patient the model also trained on. `assert_disjoint()` runs on every path that builds a split and raises on any overlap.

### Handling the imbalance

Two mechanisms, both on by default:

- **Class-balanced sampling** — `WeightedRandomSampler` with weights ∝ 1/class-frequency, so an epoch is roughly class-uniform.
- **Focal loss** (γ = 2.0) with inverse-frequency α, normalised to mean 1 so the loss scale — and therefore a sensible learning rate — doesn't depend on the dataset.

Ablate either with `--set train.sampler=none train.loss=ce`.

### Corruption sweep

Three artefacts you actually see on a ward monitor, each at five severities calibrated in **SNR (dB) relative to the beat's own RMS** — so a given severity means the same thing across records and normalisations:

| Corruption | Model | Severities (SNR) |
|---|---|---|
| `electrode_noise` | broadband noise + Hanning-windowed motion bursts | 24 / 18 / 12 / 6 / 0 dB |
| `baseline_wander` | 3 summed sinusoids in the 0.15–0.5 Hz respiration band + slow DC drift | same |
| `powerline_50hz` | 50 Hz mains + 100 Hz harmonic at 0.3× | same |

A `powerline_60hz` variant and a **real-noise** mode driven by MIT-BIH NSTDB recordings (`em`/`bw`/`ma`) are included, so the synthetic conclusions can be cross-checked against recorded artefact.

### Explainability

1-D Grad-CAM hooks the last conv block, which deliberately retains a temporal axis, giving a per-sample saliency curve upsampled back to the 256-sample beat. It's scored with **QRS mass ratio** — the fraction of saliency mass falling inside R ± 60 ms — reported against the chance level for a window that size (flat, uninformative saliency scores exactly chance). A ratio near chance means the model is *not* reading the QRS, regardless of how good its accuracy looks.

---

## Results

Run `bash scripts/run_all.sh` and fill this in from `runs/baseline/`. **These are placeholders — replace them with your own numbers before publishing.**

### DS2 (held-out patients)

| Model | Accuracy | Macro-F1 | Balanced acc. |
|---|---|---|---|
| Majority-class baseline ("always N") | _0.xxx_ | _0.xxx_ | _0.200_ |
| CE loss, no balancing | _0.xxx_ | _0.xxx_ | _0.xxx_ |
| **Focal loss + balanced sampling** | _0.xxx_ | _0.xxx_ | _0.xxx_ |

Per-class F1 (N / S / V / F / Q): _fill from `runs/baseline/test_metrics.json`_

### Robustness (macro-F1, mean over severities 1–5)

| Corruption | Clean | Mean | Worst | Δ |
|---|---|---|---|---|
| electrode_noise | _0.xxx_ | _0.xxx_ | _0.xxx_ | _−0.xxx_ |
| baseline_wander | _0.xxx_ | _0.xxx_ | _0.xxx_ | _−0.xxx_ |
| powerline_50hz | _0.xxx_ | _0.xxx_ | _0.xxx_ | _−0.xxx_ |

### Grad-CAM

| | |
|---|---|
| QRS mass ratio (R ± 60 ms) | _0.xxx_ |
| Chance level for that window | _0.169_ |
| Concentration vs chance | _x.xx×_ |

Figures land in `runs/baseline/gradcam/gradcam_{N,S,V,F,Q}.png`.

---

## Quick start

```bash
git clone https://github.com/<your-username>/cardioguard.git
cd cardioguard
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .          # optional: installs the cardioguard-* CLI entry points
```

Check the install without downloading anything (synthetic data, ~1 min on CPU):

```bash
python scripts/smoke_test.py
```

Full reproduction:

```bash
bash scripts/run_all.sh
```

...which is these five steps:

```bash
python -m cardioguard.data.download --with-noise            # ~100 MB from PhysioNet
python -m cardioguard.data.prepare --skip-download          # segment + cache beats
python -m cardioguard.train --out runs/baseline
python -m cardioguard.evaluate --checkpoint runs/baseline/best.pt
python -m cardioguard.robustness --checkpoint runs/baseline/best.pt
python -m cardioguard.explain.gradcam --checkpoint runs/baseline/best.pt
```

Any config value can be overridden from the CLI:

```bash
python -m cardioguard.train --set train.epochs=50 train.loss=ce train.sampler=none \
                                 model.base_channels=64 --out runs/ablation_no_balancing
```

CPU is fine — the full run is well under an hour on a laptop; a GPU is picked up automatically if present.

---

## Repository layout

```
src/cardioguard/
├── config.py              YAML config + dotted CLI overrides + seeding
├── engine.py              train/predict loops
├── train.py               DS1 training, patient-disjoint validation, early stopping
├── evaluate.py            DS2 evaluation, confusion matrix, majority baseline
├── robustness.py          corruption × severity sweep
├── metrics.py             macro-F1, balanced accuracy, κ, per-class P/R/F1
├── losses.py              focal loss + inverse-frequency α
├── sampling.py            class-balanced WeightedRandomSampler
├── corruptions.py         electrode noise / baseline wander / 50 Hz (+ NSTDB real noise)
├── data/
│   ├── aami.py            MIT-BIH symbol → AAMI class mapping
│   ├── interpatient.py    DS1/DS2 record lists + leakage guard
│   ├── download.py        PhysioNet fetch (MIT-BIH + NSTDB)
│   ├── segment.py         lead selection, R-centred windowing, normalisation
│   ├── dataset.py         cached splits + torch Dataset with on-the-fly corruption
│   └── prepare.py         one-shot download → segment → cache
└── explain/gradcam.py     1-D Grad-CAM + QRS mass ratio + figures
```

## Tests

```bash
pip install pytest
pytest -q
```

Covers the AAMI mapping, DS1/DS2 disjointness and the leakage guard, SNR calibration and spectral content of each corruption, the accuracy-vs-macro-F1 gap on a degenerate predictor, model and Grad-CAM shapes, and an end-to-end check that trains a tiny net on data whose label lives in a known 8-sample window and confirms Grad-CAM actually points there.

## Notes & limitations

- **Single lead, single database.** Cross-database generalisation (INCART, SVDB) is not tested; MIT-BIH-only results should not be read as clinical performance.
- **Class F and Q are tiny** in DS2. Their per-class F1 has wide confidence intervals — report them, but don't over-read them.
- **R-peaks come from the reference annotations**, not from a detector. A deployed system inherits the detector's errors too.
- **Not a medical device.** Research code, MIT licensed.

## References

- Moody & Mark (2001). *The impact of the MIT-BIH Arrhythmia Database.* IEEE Eng Med Biol.
- de Chazal, O'Dwyer & Reilly (2004). *Automatic classification of heartbeats using ECG morphology and heartbeat interval features.* IEEE TBME. — the DS1/DS2 protocol.
- ANSI/AAMI EC57: *Testing and reporting performance results of cardiac rhythm and ST segment measurement algorithms.*
- Lin et al. (2017). *Focal loss for dense object detection.* ICCV.
- Selvaraju et al. (2017). *Grad-CAM: Visual explanations from deep networks via gradient-based localization.* ICCV.
- Moody, Muldrow & Mark (1984). *A noise stress test for arrhythmia detectors.* Computers in Cardiology. — NSTDB.
