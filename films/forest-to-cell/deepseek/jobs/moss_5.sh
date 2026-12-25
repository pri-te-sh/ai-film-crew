#!/usr/bin/env bash
# Beat 4 pass 5: forest floor scene, self-calibrated light, new log/ferns/floor.
# One worker, no shards.
#   1. smoke test (320x180, 8 samples; fails if P95-P5 < 8 points)
#   2. self-calibration into work/floor_light.json if missing
#      (330, 440, 1 m, 18 cm, 3 cm, 5 mm at 480x270/32 samples, <=4 rounds,
#       one Blender process; writes work/floor_light.json)
#   3. real pictures 1280x720 / 256 samples / OPTIX into renders/l5/
#      frames 290,330,380,440,500,560,610,650,700,750
#      stills 1 m, 45 cm, 18 cm, 3 cm, 5 mm
#   4. measure.py + target table
set -euo pipefail
cd "$(dirname "$0")/.."

OUT="${OUT:-renders/l5}"
RES="${RES:-1280x720}"
SAMPLES="${SAMPLES:-256}"
DEVICE="${DEVICE:-OPTIX}"
SMOKE_OUT="${SMOKE_OUT:-renders/l5_smoke}"
LIGHT_JSON="${LIGHT_JSON:-work/floor_light.json}"
BLENDER_BIN="${BLENDER:?BLENDER environment variable is not set}"

mkdir -p "$OUT"

echo "== moss_5 SMOKE TEST first: 3 ferns, 20 clumps, 10 trees, frame 380, 320x180, 8 samples =="
if ! "$BLENDER_BIN" -b --factory-startup --python-exit-code 1 \
    --python src/floor_render.py -- --smoke --out "$SMOKE_OUT" \
    --device "$DEVICE"; then
  echo "== MOSS_5 SMOKE TEST FAILED — full render aborted; see traceback above ==" >&2
  exit 3
fi
echo "== moss_5 SMOKE TEST PASSED — starting calibration / render =="

if [ ! -f "$LIGHT_JSON" ]; then
  echo "== moss_5 SELF-CALIBRATION (one Blender process, <=4 rounds) =="
  if ! "$BLENDER_BIN" -b --factory-startup --python-exit-code 1 \
      --python src/floor_render.py -- --calibrate --device "$DEVICE"; then
    echo "== MOSS_5 CALIBRATION FAILED — see traceback above ==" >&2
    exit 4
  fi
else
  echo "== moss_5 light json exists, skipping calibration: $LIGHT_JSON =="
fi

ARGS=(--out "$OUT" --res "$RES" --samples "$SAMPLES" --device "$DEVICE"
      --frames 290 330 380 440 500 560 610 650 700 750
      --dist 1.0 0.45 0.18 0.03 0.005)
echo "== moss_5 FULL RENDER: out=$OUT res=$RES samples=$SAMPLES device=$DEVICE =="
"$BLENDER_BIN" -b --factory-startup --python-exit-code 1 \
  --python src/floor_render.py -- "${ARGS[@]}"

if [ -x ".venv/bin/python" ]; then PY=".venv/bin/python"; else PY="python3"; fi
echo "== measure.py =="
"$PY" src/measure.py --dir "$OUT" || true

echo "== brief target rows (moss_5) =="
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
    ("floor_0500.png", None),
    ("floor_0560.png", None),
    ("floor_0610.png", None),
    ("floor_0650.png", None),
    ("floor_0700.png", None),
    ("floor_0750.png", None),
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
