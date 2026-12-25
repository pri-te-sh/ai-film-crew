#!/usr/bin/env bash
# Beat 4 pass 9: smoke test, conditional recalibration, finishing frames
# into renders/l9/, motion frames 284-289 at 640x360 into frames/l9move/,
# and optional join of frames 266/270/274 where valley PNGs exist.
set -euo pipefail
cd "$(dirname "$0")/.."

OUT="${OUT:-renders/l9}"
RES="${RES:-1280x720}"
SAMPLES="${SAMPLES:-256}"
DEVICE="${DEVICE:-OPTIX}"
SMOKE_OUT="${SMOKE_OUT:-renders/l9_smoke}"
MOTION_OUT="${MOTION_OUT:-frames/l9move}"
MOTION_SAMPLES="${MOTION_SAMPLES:-128}"
BLENDER_BIN="${BLENDER:?BLENDER environment variable is not set}"
mkdir -p "$OUT" "$MOTION_OUT"

echo "== moss_9 SMOKE TEST first =="
if ! "$BLENDER_BIN" -b --factory-startup --python-exit-code 1 \
    --python src/floor_render.py -- --smoke --out "$SMOKE_OUT" \
    --device "$DEVICE"; then
  echo "== MOSS_9 SMOKE TEST FAILED — aborted; see traceback above ==" >&2
  exit 3
fi
echo "== moss_9 SMOKE TEST PASSED =="

echo "== moss_9 light check / conditional recalibration =="
if ! "$BLENDER_BIN" -b --factory-startup --python-exit-code 1 \
    --python src/floor_render.py -- --calibrate --device "$DEVICE"; then
  echo "== MOSS_9 CALIBRATION/CHECK FAILED — see traceback above ==" >&2
  exit 4
fi

echo "== moss_9 FINISHING FRAMES: out=$OUT res=$RES samples=$SAMPLES =="
"$BLENDER_BIN" -b --factory-startup --python-exit-code 1 \
  --python src/floor_render.py -- \
  --frames 264 268 274 280 290 300 312 440 500 530 \
  --out "$OUT" --res "$RES" --samples "$SAMPLES" --device "$DEVICE" \
  --force-mist-calibrate

echo "== moss_9 MOTION CHECK 284-289 at 640x360 -> $MOTION_OUT =="
"$BLENDER_BIN" -b --factory-startup --python-exit-code 1 \
  --python src/floor_render.py -- \
  --frames 284 285 286 287 288 289 \
  --out "$MOTION_OUT" --res 640x360 --samples "$MOTION_SAMPLES" \
  --device "$DEVICE" --plain-frames

if [ -x ".venv/bin/python" ]; then PY=".venv/bin/python"; else PY="python3"; fi
"$PY" - "$MOTION_OUT" <<'PY'
import os
import sys
import numpy as np
from PIL import Image

out = sys.argv[1]
seq = list(range(284, 290))
pairs = []
for a, b in zip(seq[:-1], seq[1:]):
    pa = os.path.join(out, "%04d.png" % a)
    pb = os.path.join(out, "%04d.png" % b)
    if not (os.path.exists(pa) and os.path.exists(pb)):
        print("MOTION missing pair %d->%d" % (a, b))
        continue
    ia = np.asarray(Image.open(pa).convert("RGB"), dtype=np.float64)
    ib = np.asarray(Image.open(pb).convert("RGB"), dtype=np.float64)
    pairs.append((a, b, float(np.abs(ia - ib).mean())))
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

echo "== moss_9 optional join 266/270/274 (only if valley + floor PNG exist) =="
JOIN_V="work/join9_valley"
JOIN_F="work/join9_floor"
JOIN_O="work/join9_mix"
for f in 266 270 274; do
  vf="renders/f13/valley_$(printf %04d "$f").png"
  ff="$OUT/floor_$(printf %04d "$f").png"
  if [ -f "$vf" ] && [ -f "$ff" ]; then
    mkdir -p "$JOIN_V" "$JOIN_F" "$JOIN_O"
    cp -f "$vf" "$JOIN_V/$(printf %04d "$f").png"
    cp -f "$ff" "$JOIN_F/$(printf %04d "$f").png"
    "$PY" src/join_valley.py --start "$f" --end "$f" \
      --valley "$JOIN_V" --floor "$JOIN_F" --out "$JOIN_O" || true
  else
    echo "JOIN skip $f (missing valley/floor PNG)"
  fi
done

echo "== measure.py =="
"$PY" src/measure.py --dir "$OUT" || true

echo "== brief target rows (moss_9) =="
"$PY" - "$OUT" <<'PY' || true
import os
import sys
sys.path.insert(0, "src")
import measure
out = sys.argv[1]
rows = [
    ("floor_0264.png", None), ("floor_0268.png", None),
    ("floor_0274.png", None), ("floor_0280.png", None),
    ("floor_0290.png", None), ("floor_0300.png", None),
    ("floor_0312.png", None), ("floor_0440.png", None),
    ("floor_0500.png", None), ("floor_0530.png", None),
]
for name, tgt in rows:
    p = os.path.join(out, name)
    if not os.path.exists(p):
        continue
    pct, rgb, size = measure.measure_image(p)
    print("%-16s P5/P50/P95 %5.1f/%5.1f/%5.1f  RGB %5.1f,%5.1f,%5.1f"
          % (name, pct[0], pct[1], pct[2], rgb[0], rgb[1], rgb[2]))
PY
