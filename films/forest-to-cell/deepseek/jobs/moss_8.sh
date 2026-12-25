#!/usr/bin/env bash
# Beat 4 pass 8: smoke test, conditional recalibration (only if a median is
# more than 3 points off target), the same 15 pictures into renders/l8/, and
# only motion check frames 498-503 at 640x360 into frames/l8move/.
set -euo pipefail
cd "$(dirname "$0")/.."

OUT="${OUT:-renders/l8}"
RES="${RES:-1280x720}"
SAMPLES="${SAMPLES:-256}"
DEVICE="${DEVICE:-OPTIX}"
SMOKE_OUT="${SMOKE_OUT:-renders/l8_smoke}"
MOTION_OUT="${MOTION_OUT:-frames/l8move}"
MOTION_SAMPLES="${MOTION_SAMPLES:-128}"
BLENDER_BIN="${BLENDER:?BLENDER environment variable is not set}"
mkdir -p "$OUT" "$MOTION_OUT"

echo "== moss_8 SMOKE TEST first =="
if ! "$BLENDER_BIN" -b --factory-startup --python-exit-code 1 \
    --python src/floor_render.py -- --smoke --out "$SMOKE_OUT" \
    --device "$DEVICE"; then
  echo "== MOSS_6 SMOKE TEST FAILED — aborted; see traceback above ==" >&2
  exit 3
fi
echo "== moss_8 SMOKE TEST PASSED =="

echo "== moss_8 light check / conditional recalibration =="
if ! "$BLENDER_BIN" -b --factory-startup --python-exit-code 1 \
    --python src/floor_render.py -- --calibrate --device "$DEVICE"; then
  echo "== MOSS_6 CALIBRATION/CHECK FAILED — see traceback above ==" >&2
  exit 4
fi

echo "== moss_8 FULL RENDER: out=$OUT res=$RES samples=$SAMPLES =="
"$BLENDER_BIN" -b --factory-startup --python-exit-code 1 \
  --python src/floor_render.py -- \
  --frames 290 330 380 440 500 560 610 650 700 750 \
  --dist 1.0 0.45 0.18 0.03 0.005 \
  --out "$OUT" --res "$RES" --samples "$SAMPLES" --device "$DEVICE"

echo "== moss_8 MOTION CHECK 438-443 at 640x360 -> $MOTION_OUT =="
"$BLENDER_BIN" -b --factory-startup --python-exit-code 1 \
  --python src/floor_render.py -- \
  --frames 438 439 440 441 442 443 \
  --out "$MOTION_OUT" --res 640x360 --samples "$MOTION_SAMPLES" \
  --device "$DEVICE" --plain-frames

if [ -x ".venv/bin/python" ]; then PY=".venv/bin/python"; else PY="python3"; fi
"$PY" - "$MOTION_OUT" <<'PY'
import os
import sys
import numpy as np
from PIL import Image

out = sys.argv[1]
seqs = [list(range(438, 444))]
pairs = []
for seq in seqs:
    for a, b in zip(seq[:-1], seq[1:]):
        pa = os.path.join(out, "%04d.png" % a)
        pb = os.path.join(out, "%04d.png" % b)
        if not (os.path.exists(pa) and os.path.exists(pb)):
            print("MOTION missing pair %d->%d" % (a, b))
            continue
        ia = np.asarray(Image.open(pa).convert("RGB"), dtype=np.float64)
        ib = np.asarray(Image.open(pb).convert("RGB"), dtype=np.float64)
        d = float(np.abs(ia - ib).mean())
        pairs.append((a, b, d))
if not pairs:
    print("MOTION no pairs measured")
    sys.exit(1)
vals = np.array([p[2] for p in pairs])
med = float(np.median(vals))
print("MOTION neighbour mean differences (0-255): " + ", ".join(
    "%d-%d=%.2f" % (a, b, d) for a, b, d in pairs))
print("MOTION median difference = %.2f (flag threshold 1.5x = %.2f)"
      % (med, 1.5 * med))
flagged = [(a, b, d) for a, b, d in pairs if d > 1.5 * med]
if flagged:
    for a, b, d in flagged:
        print("MOTION FLAG %d-%d diff=%.2f > 1.5 * median %.2f"
              % (a, b, d, med))
else:
    print("MOTION no frame pair exceeds 1.5x median")
PY

echo "== moss_8 TIMING: one 1920x1080 frame 440 at 128 samples =="
TIMING_OUT="${TIMING_OUT:-work/floor8_timing}"
mkdir -p "$TIMING_OUT"
"$BLENDER_BIN" -b --factory-startup --python-exit-code 1 \
  --python src/floor_render.py -- \
  --frames 440 --out "$TIMING_OUT" --res 1920x1080 --samples 128 \
  --device "$DEVICE" --plain-frames

echo "== measure.py =="
"$PY" src/measure.py --dir "$OUT" || true

echo "== brief target rows (moss_8) =="
"$PY" - "$OUT" <<'PY' || true
import os
import sys
sys.path.insert(0, "src")
import measure
out = sys.argv[1]
rows = [
    ("floor_0290.png", None),
    ("floor_0330.png", ((13, 28, 52), (28, 29, 25))),
    ("floor_0380.png", ((13, 28, 52), (28, 29, 25))),
    ("floor_0440.png", ((13, 28, 52), (28, 29, 25))),
    ("floor_0500.png", None), ("floor_0560.png", None),
    ("floor_0610.png", None), ("floor_0650.png", None),
    ("floor_0700.png", None), ("floor_0750.png", None),
    ("log_1m.png", ((11, 24, 56), (28, 29, 20))),
    ("moss_45cm.png", ((6, 20, 50), (18, 21, 11))),
    ("moss_18cm.png", ((4, 18, 48), (18, 21, 11))),
    ("moss_3cm.png", ((5, 22, 50), (22, 27, 14))),
    ("leaf_5mm.png", ((5, 31, 54), (28, 34, 17))),
]
for name, tgt in rows:
    p = os.path.join(out, name)
    if not os.path.exists(p):
        continue
    pct, rgb, size = measure.measure_image(p)
    if tgt is not None:
        tstr = ("target %2.0f/%2.0f/%2.0f  RGB %2.0f,%2.0f,%2.0f"
                % (*tgt[0], *tgt[1]))
    else:
        tstr = "(no target row)"
    print("%-16s P5/P50/P95 %5.1f/%5.1f/%5.1f  RGB %5.1f,%5.1f,%5.1f  %s"
          % (name, pct[0], pct[1], pct[2],
             rgb[0], rgb[1], rgb[2], tstr))
PY
