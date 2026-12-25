#!/usr/bin/env bash
# Beat 5/6 pass-4: unified leaf/cell look.
# Stills -> renders/m4: leaf 1500/400/250, cell 170/120/70/40/20/250
#   (leaf_250um.png and cell_250um.png are both versions at 250 um).
# Motion -> frames/micro_test4: every 3rd frame 829..1104 (830..1102 + 1104
#   endpoint), 960x540, 96 samples.  --frames mode uses leaf above 300 um,
#   cell below 200 um and crossfades the two versions in ln(distance) over
#   24 fractional frames (874..897) centred on 250 um.
# Resumable (renderer skips existing frames) and honours SHARD=i/n over all
# stills + frames.
set -euo pipefail
cd "$(dirname "$0")/.."

BLENDER="${BLENDER:-blender}"
OUT="${OUT:-renders/m4}"
FRAME_OUT="${FRAME_OUT:-frames/micro_test4}"
RES="${RES:-1280x720}"
SAMPLES="${SAMPLES:-256}"
DEVICE="${DEVICE:-OPTIX}"
FRAME_RES="${FRAME_RES:-960x540}"
FRAME_SAMPLES="${FRAME_SAMPLES:-96}"
F_START="${F_START:-829}"
F_END="${F_END:-1104}"
F_STEP="${F_STEP:-3}"

ITEMS=("leaf:1500" "leaf:400" "leaf:250" "cell:170" "cell:120" "cell:70" \
       "cell:40" "cell:20" "cell:250")
LAST_F=$F_START
while [ "$LAST_F" -le "$F_END" ]; do
  ITEMS+=("frame:$LAST_F")
  LAST_F=$((LAST_F + F_STEP))
done
# include the end frame 1104 explicitly (829 + 3k lands on 1102)
if [ "${ITEMS[${#ITEMS[@]}-1]}" != "frame:$F_END" ]; then
  ITEMS+=("frame:$F_END")
fi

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
echo "== micro_4: out=$OUT frames=$FRAME_OUT res=$RES/$FRAME_RES samples=$SAMPLES/$FRAME_SAMPLES device=$DEVICE shard=${SHARD:-all} =="
echo "items (${#SELECTED[@]}): ${SELECTED[*]}"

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

if [ -x ".venv/bin/python" ]; then PY=".venv/bin/python"; else PY="python3"; fi
STILLS=()
for f in "$OUT"/leaf_1500um.png "$OUT"/leaf_400um.png "$OUT"/leaf_250um.png \
         "$OUT"/cell_170um.png "$OUT"/cell_120um.png "$OUT"/cell_70um.png \
         "$OUT"/cell_40um.png "$OUT"/cell_20um.png "$OUT"/cell_250um.png; do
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
