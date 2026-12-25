#!/usr/bin/env bash
# Beat 4 pass 3: dense carpet, real forest background, clear dew, hero leaf
# shape/clasp, thinner olive/brown stems, lower close-up exposure.
# Renders to renders/l3/ at 1280x720, 256 samples, OPTIX:
#   dist 2.5 m, 1.0 m, 45 cm, 18 cm, 6 cm, 3 cm, 19 mm, 12 mm, 5 mm
#   (log_2p5m.png, log_1m.png, moss_45cm.png, moss_18cm.png, moss_6cm.png,
#    moss_3cm.png, moss_19mm.png, leaf_12mm.png, leaf_5mm.png)
# then runs src/measure.py and prints the brief target rows.
# Prints build time and render time for each picture (from moss_render.py).
# Honours SHARD=i/n over the nine distances.
set -euo pipefail
cd "$(dirname "$0")/.."

OUT="${OUT:-renders/l3}"
RES="${RES:-1280x720}"
SAMPLES="${SAMPLES:-256}"
DEVICE="${DEVICE:-OPTIX}"

ALL=("2.5" "1.0" "0.45" "0.18" "0.06" "0.03" "0.019" "0.012" "0.005")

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
  echo "shard ${SHARD}: no distances selected"
  exit 0
fi

mkdir -p "$OUT"
echo "== moss_3: out=$OUT res=$RES samples=$SAMPLES device=$DEVICE =="
echo "distances(m): ${SELECTED[*]}"

"${BLENDER:?BLENDER environment variable is not set}" \
  -b --factory-startup --python-exit-code 1 \
  --python src/moss_render.py -- \
  --dist "${SELECTED[@]}" --out "$OUT" \
  --res "$RES" --samples "$SAMPLES" --device "$DEVICE"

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
    ("log_2p5m.png", None),
    ("log_1m.png", "Log at 1 m"),
    ("moss_45cm.png", "Moss 25-5 cm"),
    ("moss_18cm.png", "Moss 25-5 cm"),
    ("moss_6cm.png", "Moss 25-5 cm"),
    ("moss_3cm.png", "Leaf 12-5 mm"),
    ("moss_19mm.png", "Leaf 12-5 mm"),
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
