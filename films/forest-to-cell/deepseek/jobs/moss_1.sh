#!/usr/bin/env bash
# Beat 4 (mossy log top) asset job 1.
# Renders to renders/l1/ at 1280x720, 256 samples, OPTIX:
#   log_1m.png, moss_45cm.png, moss_18cm.png, moss_6cm.png, moss_3cm.png,
#   moss_19mm.png, leaf_12mm.png  (distances from src/path.py)
#   shoots_8_grey.png             (the 8 shoot individuals side by side on grey)
# Prints triangles, instances, build and render seconds via moss_render.py,
# then measures the finished stills with src/measure.py and compares against
# the brief rows "Log at 1 m", "Moss 25-5 cm" and "Leaf 12-5 mm".
# Honours SHARD=i/n over the eight items.
set -euo pipefail
cd "$(dirname "$0")/.."

OUT="${OUT:-renders/l1}"
RES="${RES:-1280x720}"
SAMPLES="${SAMPLES:-256}"
DEVICE="${DEVICE:-OPTIX}"

ALL=(
  "dist:1.0"
  "dist:0.45"
  "dist:0.18"
  "dist:0.06"
  "dist:0.03"
  "dist:0.019"
  "dist:0.012"
  "shoots8"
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
echo "== moss_1: out=$OUT res=$RES samples=$SAMPLES device=$DEVICE =="
echo "items: ${SELECTED[*]}"

DISTS=()
WANT_SHOOTS8=0
for item in "${SELECTED[@]}"; do
  if [ "$item" = "shoots8" ]; then
    WANT_SHOOTS8=1
  else
    DISTS+=("${item#dist:}")
  fi
done

BLENDER_BIN="${BLENDER:?BLENDER environment variable is not set}"
if [ "${#DISTS[@]}" -gt 0 ]; then
  EXTRA=()
  if [ "$WANT_SHOOTS8" -eq 1 ]; then EXTRA+=(--shoots8); fi
  "$BLENDER_BIN" -b --factory-startup --python-exit-code 1 \
    --python src/moss_render.py -- \
    --dist "${DISTS[@]}" --out "$OUT" \
    --res "$RES" --samples "$SAMPLES" --device "$DEVICE" \
    "${EXTRA[@]}"
elif [ "$WANT_SHOOTS8" -eq 1 ]; then
  "$BLENDER_BIN" -b --factory-startup --python-exit-code 1 \
    --python src/moss_render.py -- \
    --view shoots8 --out "$OUT" \
    --res "$RES" --samples "$SAMPLES" --device "$DEVICE"
fi

# ---- measurements on whatever stills exist ----
if [ -x ".venv/bin/python" ]; then PY=".venv/bin/python"; else PY="python3"; fi
echo "== measure.py =="
"$PY" src/measure.py --dir "$OUT" || true

echo "== brief target rows (Log at 1 m / Moss 25-5 cm / Leaf 12-5 mm) =="
"$PY" - "$OUT" <<'PY' || true
import os
import sys
sys.path.insert(0, "src")
import measure

out = sys.argv[1]
rows = [
    ("log_1m.png", "Log at 1 m"),
    ("moss_45cm.png", None),
    ("moss_18cm.png", "Moss 25-5 cm"),
    ("moss_6cm.png", "Moss 25-5 cm"),
    ("moss_3cm.png", "Leaf 12-5 mm"),
    ("moss_19mm.png", "Leaf 12-5 mm"),
    ("leaf_12mm.png", "Leaf 12-5 mm"),
    ("shoots_8_grey.png", None),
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
    print("%-18s P5/P50/P95 %5.1f/%5.1f/%5.1f  RGB %5.1f,%5.1f,%5.1f  %s"
          % (name, pct[0], pct[1], pct[2],
             rgb[0], rgb[1], rgb[2], tstr))
PY
