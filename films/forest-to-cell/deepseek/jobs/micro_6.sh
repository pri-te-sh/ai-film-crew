#!/usr/bin/env bash
# Beat 5/6 pass-6: polish + join with moss.
# Stills -> renders/m6/ at 1280x720:
#   cell_120um.png, cell_40um.png, cell_20um.png (opaque RGB)
#   leaf_5mm.png, leaf_3.5mm.png, leaf_2.5mm.png, leaf_1.7mm.png (RGBA leaf-only)
# Motion -> frames/micro_test6/: every 3rd frame from the first frame where
#   path distance <= 6 mm to 880, 960x540, 96 samples.  Frames above the
#   leaf-fill distance are RGBA leaf-only (transparent background); closer
#   frames are opaque.  Resumable (skip existing); temp-then-rename.
# SHARD=i/n splits stills by item index and frames via renderer --shard.
# If frames/moss exists, runs src/join.py into frames/micro_join6.
set -euo pipefail
cd "$(dirname "$0")/.."

BLENDER="${BLENDER:-blender}"
OUT="${OUT:-renders/m6}"
FRAME_OUT="${FRAME_OUT:-frames/micro_test6}"
MOSS_DIR="${MOSS_DIR:-frames/moss}"
JOIN_OUT="${JOIN_OUT:-frames/micro_join6}"
RES="${RES:-1280x720}"
SAMPLES="${SAMPLES:-256}"
DEVICE="${DEVICE:-OPTIX}"
FRAME_RES="${FRAME_RES:-960x540}"
FRAME_SAMPLES="${FRAME_SAMPLES:-96}"
F_END="${F_END:-880}"
F_STEP="${F_STEP:-3}"

if [ -x ".venv/bin/python" ]; then PY=".venv/bin/python"; else PY="python3"; fi
# First frame where path distance <= 6 mm, via path.py
START_FRAME="$("$PY" - <<'PY'
import math, sys
sys.path.insert(0, "src")
import path
f0 = int(math.floor(path.frame_for_distance(0.006))) - 3
f = None
for k in range(max(1, f0), f0 + 12):
    if path.state(k).distance <= 0.006 + 1e-12:
        f = k
        break
if f is None:
    f = int(round(path.frame_for_distance(0.006)))
print(f)
PY
)"
START_DIST="$("$PY" -c "import sys; sys.path.insert(0,'src'); import path; print(f'{path.state($START_FRAME).distance*1e3:.3f}')")"
echo "== micro_6: out=$OUT frames=$FRAME_OUT res=$RES/$FRAME_RES samples=$SAMPLES/$FRAME_SAMPLES device=$DEVICE shard=${SHARD:-all} =="
echo "== 6 mm start (path.py): frame=$START_FRAME distance=${START_DIST}mm =="

STILL_ITEMS=("cell:120" "cell:40" "cell:20" "leaf:5000" "leaf:3500" "leaf:2500" "leaf:1700")
declare -a SELECTED
if [ -n "${SHARD:-}" ]; then
  IFS='/' read -r SHARD_I SHARD_N <<< "$SHARD"
  if [ -z "${SHARD_N:-}" ] || [ "$SHARD_N" -lt 1 ] 2>/dev/null; then
    echo "bad SHARD='$SHARD' (expected i/n)" >&2
    exit 2
  fi
  for idx in "${!STILL_ITEMS[@]}"; do
    if [ $(( idx % SHARD_N )) -eq $(( SHARD_I - 1 )) ]; then
      SELECTED+=("${STILL_ITEMS[$idx]}")
    fi
  done
else
  SELECTED=("${STILL_ITEMS[@]}")
fi

FRAMES=()
f=$START_FRAME
while [ "$f" -le "$F_END" ]; do
  FRAMES+=("$f")
  f=$((f + F_STEP))
done
if [ "${FRAMES[${#FRAMES[@]}-1]}" != "$F_END" ]; then FRAMES+=("$F_END"); fi

mkdir -p "$OUT" "$FRAME_OUT"
echo "stills (${#SELECTED[@]}): ${SELECTED[*]:-none}; frames total=${#FRAMES[@]} ($START_FRAME..$F_END step $F_STEP + end)"

for VIEW in cell leaf; do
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

FSPEC="$(IFS=,; echo "${FRAMES[*]}")"
SHARD_ARGS=()
if [ -n "${SHARD:-}" ]; then SHARD_ARGS=(--shard "$SHARD"); fi
$BLENDER -b --factory-startup --python-exit-code 1 \
  --python src/micro_render.py -- \
  --frames "$FSPEC" --out "$FRAME_OUT" \
  --res "$FRAME_RES" --samples "$FRAME_SAMPLES" --device "$DEVICE" \
  "${SHARD_ARGS[@]}"

STILLS=()
for f in "$OUT"/cell_120um.png "$OUT"/cell_40um.png "$OUT"/cell_20um.png \
         "$OUT"/leaf_5mm.png "$OUT"/leaf_3.5mm.png "$OUT"/leaf_2.5mm.png \
         "$OUT"/leaf_1.7mm.png; do
  if [ -f "$f" ]; then STILLS+=("$f"); fi
done
if [ "${#STILLS[@]}" -gt 0 ]; then
  echo "== measure =="
  "$PY" src/measure.py --honeycomb "${STILLS[@]}" || true
fi

if [ -d "$MOSS_DIR" ] && ls "$MOSS_DIR"/*.png >/dev/null 2>&1; then
  echo "== join with moss =="
  "$PY" src/join.py --moss "$MOSS_DIR" --rgba "$FRAME_OUT" \
    --opaque "$FRAME_OUT" --out "$JOIN_OUT" \
    --start "$START_FRAME" --end "$F_END" || true
else
  echo "== join skipped: no moss frames in $MOSS_DIR (run src/join.py when available) =="
fi
