#!/usr/bin/env bash
# Beat 5/6 pass-3: cell stills 170/120/70/40/20 + leaf 1500/400 at 1280x720,
# and every 4th motion frame 940..1104 at 960x540/96 samples into
# frames/micro_test (resumable, skips existing).  Honours SHARD=i/n over all
# stills + frames so several processes can share the work.
set -euo pipefail
cd "$(dirname "$0")/.."

BLENDER="${BLENDER:-blender}"
OUT="${OUT:-renders/m3}"
FRAME_OUT="${FRAME_OUT:-frames/micro_test}"
RES="${RES:-1280x720}"
SAMPLES="${SAMPLES:-256}"
DEVICE="${DEVICE:-OPTIX}"
FRAME_RES="${FRAME_RES:-960x540}"
FRAME_SAMPLES="${FRAME_SAMPLES:-96}"
F_START="${F_START:-940}"
F_END="${F_END:-1104}"
F_STEP="${F_STEP:-4}"

# Items: five cell stills, two leaf stills, every 4th frame
ITEMS=("leaf:1500" "leaf:400" "cell:170" "cell:120" "cell:70" "cell:40" "cell:20")
for ((f = F_START; f <= F_END; f += F_STEP)); do
  ITEMS+=("frame:$f")
done

declare -a SELECTED
if [ -n "${SHARD:-}" ]; then
  IFS='/' read -r SHARD_I SHARD_N <<< "$SHARD"
  if [ -z "${SHARD_N:-}" ] || [ "$SHARD_N" -lt 1 ] 2>/dev/null; then
    echo "bad SHARD='$SHARD' (expected i/n)" >&2
    exit 2
  fi
  for idx in "${!ITEMS[@]}"; do
    if [ $(( idx % SHARD_N )) -eq $(( SHARD_I - 1 )) ]; then
      SELECTED+=("${ITEMS[$idx]}")
    fi
  done
else
  SELECTED=("${ITEMS[@]}")
fi
if [ "${#SELECTED[@]}" -eq 0 ]; then
  echo "shard ${SHARD}: no items selected"
  exit 0
fi

mkdir -p "$OUT" "$FRAME_OUT"
echo "== micro_3: out=$OUT frames=$FRAME_OUT res=$RES/$FRAME_RES samples=$SAMPLES/$FRAME_SAMPLES device=$DEVICE shard=${SHARD:-all} =="
echo "items (${#SELECTED[@]}): ${SELECTED[*]}"

# ---- stills grouped by view ----
for VIEW in leaf cell; do
  DISTS=()
  for item in "${SELECTED[@]}"; do
    v="${item%%:*}"; d="${item##*:}"
    if [ "$v" = "$VIEW" ]; then DISTS+=("$d"); fi
  done
  if [ "${#DISTS[@]}" -eq 0 ]; then continue; fi
  $BLENDER -b --factory-startup --python-exit-code 1 \
    --python src/micro_render.py -- \
    --view "$VIEW" --dist "${DISTS[@]}" --out "$OUT" \
    --res "$RES" --samples "$SAMPLES" --device "$DEVICE"
done

# ---- motion frames (every 4th, resumable via renderer's skip-existing) ----
FRAMES=()
for item in "${SELECTED[@]}"; do
  v="${item%%:*}"; d="${item##*:}"
  if [ "$v" = "frame" ]; then FRAMES+=("$d"); fi
done
if [ "${#FRAMES[@]}" -gt 0 ]; then
  FSPEC="$(IFS=,; echo "${FRAMES[*]}")"
  $BLENDER -b --factory-startup --python-exit-code 1 \
    --python src/micro_render.py -- \
    --frames "$FSPEC" --out "$FRAME_OUT" \
    --res "$FRAME_RES" --samples "$FRAME_SAMPLES" --device "$DEVICE"
fi

# ---- measurements + leaf honeycomb check (best effort) ----
if [ -x ".venv/bin/python" ]; then PY=".venv/bin/python"; else PY="python3"; fi
STILLS=()
for f in "$OUT"/leaf_1500um.png "$OUT"/leaf_400um.png "$OUT"/cell_170um.png \
         "$OUT"/cell_120um.png "$OUT"/cell_70um.png "$OUT"/cell_40um.png \
         "$OUT"/cell_20um.png; do
  if [ -f "$f" ]; then STILLS+=("$f"); fi
done
if [ "${#STILLS[@]}" -gt 0 ]; then
  echo "== measure =="
  "$PY" src/measure.py --honeycomb "${STILLS[@]}" || true
fi
