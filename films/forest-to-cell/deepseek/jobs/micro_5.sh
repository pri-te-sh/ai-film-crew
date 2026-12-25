#!/usr/bin/env bash
# Beat 5/6 pass-5 final micro:
# Stills -> renders/m5/: leaf 400, both versions at 250 (leaf_250um.png,
#   cell_250um.png), cell 120/40/20 at 1280x720.
# Motion -> frames/micro_test5/: every 3rd frame 829..1104 (829..1102 + 1104
#   endpoint) at 960x540, 96 samples.  Renderer handles leaf/cell versions,
#   in-process numpy+bpy linear-light crossfade over 24 fractional frames
#   around 250 um, skip-existing and temp-then-rename.
# Resumable; SHARD=i/n splits stills by item index and frames by frame%n.
set -euo pipefail
cd "$(dirname "$0")/.."

BLENDER="${BLENDER:-blender}"
OUT="${OUT:-renders/m5}"
FRAME_OUT="${FRAME_OUT:-frames/micro_test5}"
RES="${RES:-1280x720}"
SAMPLES="${SAMPLES:-256}"
DEVICE="${DEVICE:-OPTIX}"
FRAME_RES="${FRAME_RES:-960x540}"
FRAME_SAMPLES="${FRAME_SAMPLES:-96}"
F_START="${F_START:-829}"
F_END="${F_END:-1104}"
F_STEP="${F_STEP:-3}"

STILL_ITEMS=("leaf:400" "leaf:250" "cell:250" "cell:120" "cell:40" "cell:20")
FRAMES=()
f=$F_START
while [ "$f" -le "$F_END" ]; do
  FRAMES+=("$f")
  f=$((f + F_STEP))
done
if [ "${FRAMES[${#FRAMES[@]}-1]}" != "$F_END" ]; then
  FRAMES+=("$F_END")
fi

declare -a SELECTED_STILLS
if [ -n "${SHARD:-}" ]; then
  IFS='/' read -r SHARD_I SHARD_N <<< "$SHARD"
  if [ -z "${SHARD_N:-}" ] || [ "$SHARD_N" -lt 1 ] 2>/dev/null; then
    echo "bad SHARD='$SHARD' (expected i/n)" >&2
    exit 2
  fi
  for idx in "${!STILL_ITEMS[@]}"; do
    if [ $(( idx % SHARD_N )) -eq $(( SHARD_I - 1 )) ]; then
      SELECTED_STILLS+=("${STILL_ITEMS[$idx]}")
    fi
  done
else
  SELECTED_STILLS=("${STILL_ITEMS[@]}")
fi

mkdir -p "$OUT" "$FRAME_OUT"
echo "== micro_5: out=$OUT frames=$FRAME_OUT res=$RES/$FRAME_RES samples=$SAMPLES/$FRAME_SAMPLES device=$DEVICE shard=${SHARD:-all} =="
echo "stills (${#SELECTED_STILLS[@]}): ${SELECTED_STILLS[*]:-none}; frames total=${#FRAMES[@]}"

for VIEW in leaf cell; do
  DISTS=()
  for item in "${SELECTED_STILLS[@]}"; do
    v="${item%%:*}"; d="${item##*:}"
    if [ "$v" = "$VIEW" ]; then DISTS+=("$d"); fi
  done
  if [ "${#DISTS[@]}" -eq 0 ]; then continue; fi
  $BLENDER -b --factory-startup --python-exit-code 1 \
    --python src/micro_render.py -- \
    --view "$VIEW" --dist "${DISTS[@]}" --out "$OUT" \
    --res "$RES" --samples "$SAMPLES" --device "$DEVICE"
done

FSPEC="$(IFS=,; echo "${FRAMES[*]}")"
SHARD_ARGS=()
if [ -n "${SHARD:-}" ]; then SHARD_ARGS=(--shard "$SHARD"); fi
$BLENDER -b --factory-startup --python-exit-code 1 \
  --python src/micro_render.py -- \
  --frames "$FSPEC" --out "$FRAME_OUT" \
  --res "$FRAME_RES" --samples "$FRAME_SAMPLES" --device "$DEVICE" \
  "${SHARD_ARGS[@]}"

if [ -x ".venv/bin/python" ]; then PY=".venv/bin/python"; else PY="python3"; fi
STILLS=()
for f in "$OUT"/leaf_400um.png "$OUT"/leaf_250um.png "$OUT"/cell_250um.png \
         "$OUT"/cell_120um.png "$OUT"/cell_40um.png "$OUT"/cell_20um.png; do
  if [ -f "$f" ]; then STILLS+=("$f"); fi
done
if [ "${#STILLS[@]}" -gt 0 ]; then
  echo "== measure =="
  "$PY" src/measure.py --honeycomb "${STILLS[@]}" || true
fi
if [ -f "$OUT/leaf_250um.png" ] && [ -f "$OUT/cell_250um.png" ]; then
  echo "== 250 um frame comparison (leaf version vs cell version) =="
  "$PY" src/measure.py --compare "$OUT/leaf_250um.png" "$OUT/cell_250um.png" || true
fi
