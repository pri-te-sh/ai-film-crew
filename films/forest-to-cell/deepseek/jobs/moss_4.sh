#!/usr/bin/env bash
# Beat 4 pass 4 / new forest floor scene.
# Renders to renders/l4/ at 1280x720, 256 samples, OPTIX:
#   floor path frames 258, 290, 330, 380, 440, 500, 560, 610, 650
#   (floor_0258.png ... floor_0650.png)
#   plus moss close-ups: 1 m, 45 cm, 18 cm, 3 cm, 12 mm, 5 mm
#   (log_1m.png, moss_45cm.png, moss_18cm.png, moss_3cm.png,
#    leaf_12mm.png, leaf_5mm.png)
# Prints build time and per-picture render time from src/floor_render.py,
# then runs src/measure.py and a brief target table.
# Honours SHARD=i/n over the 15 items.
set -euo pipefail
cd "$(dirname "$0")/.."

OUT="${OUT:-renders/l4}"
RES="${RES:-1280x720}"
SAMPLES="${SAMPLES:-256}"
DEVICE="${DEVICE:-OPTIX}"

ALL=(
  "frame:258" "frame:290" "frame:330" "frame:380" "frame:440"
  "frame:500" "frame:560" "frame:610" "frame:650"
  "dist:1.0" "dist:0.45" "dist:0.18" "dist:0.03"
  "dist:0.012" "dist:0.005"
)

declare -a SELECTED
if [ -n "${SHARD:-}" ]; then
  IFS='/' read -r SHARD_I SHARD_N <<< "$SHARD"
  if [ -z "${SHARD_N:-}" ] || [ "$SHARD_N" -lt 1 ] 2>/dev/null; then
    echo "bad SHARD='$SHARD' (expected i/n)" >&2
    exit 2
  fi
  if [ "$SHARD_I" -lt 1 ] || [ "$SHARD_I" -gt "$SHARD_N" ]; then
    echo "bad SHARD='$SHARD' (need 1 <= i <= n)" >&2
    exit 2
  fi
  for idx in "${!ALL[@]}"; do
    if [ $(( idx % SHARD_N )) -eq $(( SHARD_I - 1 )) ]; then
      SELECTED+=("${ALL[$idx]}")
    fi
  done
else
  SELECTED=("${ALL[@]}")
fi

if [ "${#SELECTED[@]}" -eq 0 ]; then
  echo "shard ${SHARD}: no items selected"
  exit 0
fi

mkdir -p "$OUT"
echo "== moss_4: out=$OUT res=$RES samples=$SAMPLES device=$DEVICE =="
echo "items: ${SELECTED[*]}"

SMOKE_OUT="${SMOKE_OUT:-renders/l4_smoke}"
if [ "${SKIP_SMOKE:-0}" != "1" ]; then
  echo "== moss_4 SMOKE TEST first: 3 ferns, 20 clumps, 10 trees, frame 380, 320x180, 8 samples =="
  if ! "${BLENDER:?BLENDER environment variable is not set}" \
      -b --factory-startup --python-exit-code 1 \
      --python src/floor_render.py -- --smoke --out "$SMOKE_OUT" --device "$DEVICE"; then
    echo "== MOSS_4 SMOKE TEST FAILED — full render aborted; see traceback above ==" >&2
    exit 3
  fi
  echo "== moss_4 SMOKE TEST PASSED — starting full render =="
fi

FRAMES=()
DISTS=()
for item in "${SELECTED[@]}"; do
  case "$item" in
    frame:*) FRAMES+=("${item#frame:}") ;;
    dist:*) DISTS+=("${item#dist:}") ;;
  esac
done

ARGS=(--out "$OUT" --res "$RES" --samples "$SAMPLES" --device "$DEVICE")
if [ "${#FRAMES[@]}" -gt 0 ]; then ARGS+=(--frames "${FRAMES[@]}"); fi
if [ "${#DISTS[@]}" -gt 0 ]; then ARGS+=(--dist "${DISTS[@]}"); fi

"${BLENDER:?BLENDER environment variable is not set}" \
  -b --factory-startup --python-exit-code 1 \
  --python src/floor_render.py -- "${ARGS[@]}"

if [ -x ".venv/bin/python" ]; then PY=".venv/bin/python"; else PY="python3"; fi
echo "== measure.py =="
"$PY" src/measure.py --dir "$OUT" || true

echo "== brief target rows =="
"$PY" - "$OUT" <<'PY' || true
import os
import sys
sys.path.insert(0, "src")
import measure

out = sys.argv[1]
rows = [
    ("floor_0258.png", None), ("floor_0290.png", None),
    ("floor_0330.png", None),
    ("floor_0380.png", "Floor 9-4 m"),
    ("floor_0440.png", "Floor 9-4 m"),
    ("floor_0500.png", None),
    ("floor_0560.png", None), ("floor_0610.png", None),
    ("floor_0650.png", None),
    ("log_1m.png", "Log at 1 m"),
    ("moss_45cm.png", "Moss 25-5 cm"),
    ("moss_18cm.png", "Moss 25-5 cm"),
    ("moss_3cm.png", "Leaf 12-5 mm"),
    ("leaf_12mm.png", "Leaf 12-5 mm"),
    ("leaf_5mm.png", "Leaf 12-5 mm"),
]
for name, target in rows:
    p = os.path.join(out, name)
    if not os.path.exists(p):
        continue
    pct, rgb, size = measure.measure_image(p)
    if target and target in measure.TARGETS:
        tpct, trgb = measure.TARGETS[target]
        tstr = ("target[%s] %2.0f/%2.0f/%2.0f  RGB %2.0f,%2.0f,%2.0f"
                % (target, tpct[0], tpct[1], tpct[2],
                   trgb[0], trgb[1], trgb[2]))
    else:
        tstr = "(no brief row)"
    print("%-16s P5/P50/P95 %5.1f/%5.1f/%5.1f  RGB %5.1f,%5.1f,%5.1f  %s"
          % (name, pct[0], pct[1], pct[2],
             rgb[0], rgb[1], rgb[2], tstr))
PY
