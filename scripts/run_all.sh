#!/usr/bin/env bash
# End-to-end reproduction: download -> train -> evaluate -> robustness -> Grad-CAM.
set -euo pipefail

OUT=${OUT:-runs/baseline}

echo "==> 1/5 downloading MIT-BIH (+ NSTDB noise records)"
python -m cardioguard.data.download --with-noise

echo "==> 2/5 segmenting beats and caching splits"
python -m cardioguard.data.prepare --skip-download

echo "==> 3/5 training on DS1"
python -m cardioguard.train --out "$OUT"

echo "==> 4/5 evaluating on DS2"
python -m cardioguard.evaluate --checkpoint "$OUT/best.pt" --out "$OUT/ds2_metrics.json"

echo "==> 5/5 robustness sweep + Grad-CAM audit"
python -m cardioguard.robustness --checkpoint "$OUT/best.pt" --out "$OUT/robustness.json"
python -m cardioguard.explain.gradcam --checkpoint "$OUT/best.pt" --out-dir "$OUT/gradcam"

echo "done. artifacts in $OUT"
