#!/usr/bin/env bash
# Beat 5/6 part two: same five stills at 1280x720/256 samples into renders/m2,
# plus motion frames 1000 and 1001 at 1920x1080 (frames/micro/NNNN.png, also
# copied into renders/m2), then measurement + honeycomb pass check.
# Honours SHARD=i/n over the seven items (five stills + two frames).
set -euo pipefail
cd "$(dirname "$0")/.."

BLENDER="${BLENDER:-blender}"
OUT="${OUT:-renders/m2}"
FRAME_OUT="${FRAME_OUT:-frames/micro}"
RES="${RES:-1280x720}"
SAMPLES="${SAMPLES:-256}"
DEVICE="${DEVICE:-OPTIX}"
FRAME_RES="${FRAME_RES:-1920x1080}"

ALL=("leaf:1500" "leaf:400" "cell:120" "cell:40" "cell:20" "frame:1000" "frame:1001")

declare -a SELECTED
if [ -n "${SHARD:-}" ]; then
  IFS='/' read -r SHARD_I SHARD_N <<< "$SHARD"
  if [ -z "${SHARD_N:-}" ] || [ "$SHARD_N" -lt 1 ] 2>/dev/null; then
    echo "bad SHARD='$SHARD' (expected i/n)" >&2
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

mkdir -p "$OUT" "$FRAME_OUT"
echo "== micro_2: out=$OUT frames=$FRAME_OUT res=$RES samples=$SAMPLES device=$DEVICE =="
echo "items: ${SELECTED[*]}"

# ---- stills grouped by view (build geometry once per view) ----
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

# ---- motion frames 1000 and 1001 (follows src/path.py state(frame)) ----
FRAMES=()
for item in "${SELECTED[@]}"; do
  v="${item%%:*}"; d="${item##*:}"
  if [ "$v" = "frame" ]; then FRAMES+=("$d"); fi
done
if [ "${#FRAMES[@]}" -gt 0 ]; then
  # contiguous range if possible
  FSPEC="${FRAMES[0]}"
  if [ "${#FRAMES[@]}" -eq 2 ] && [ $(( FRAMES[1] - FRAMES[0] )) -eq 1 ]; then
    FSPEC="${FRAMES[0]}-${FRAMES[1]}"
  elif [ "${#FRAMES[@]}" -gt 1 ]; then
    FSPEC="$(IFS=,; echo "${FRAMES[*]}")"
  fi
  $BLENDER -b --factory-startup --python-exit-code 1 \
    --python src/micro_render.py -- \
    --frames "$FSPEC" --out "$FRAME_OUT" \
    --res "$FRAME_RES" --samples "$SAMPLES" --device "$DEVICE"
  for f in "${FRAMES[@]}"; do
    src=$(printf "%s/%04d.png" "$FRAME_OUT" "$f")
    if [ -f "$src" ]; then
      cp -f "$src" "$OUT/$f.png"
    fi
  done
fi

# ---- measurements + point-1 honeycomb pass check from finished stills ----
if [ -x ".venv/bin/python" ]; then PY=".venv/bin/python"; else PY="python3"; fi
STILLS=()
for f in "$OUT"/leaf_1500um.png "$OUT"/leaf_400um.png "$OUT"/cell_120um.png \
         "$OUT"/cell_40um.png "$OUT"/cell_20um.png; do
  if [ -f "$f" ]; then STILLS+=("$f"); fi
done
if [ "${#STILLS[@]}" -gt 0 ]; then
  echo "== measure =="
  "$PY" src/measure.py --honeycomb "${STILLS[@]}" || true
fi
