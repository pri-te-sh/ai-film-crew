#!/usr/bin/env bash
# Beat 5/6 part-one stills: leaf at 1.5 mm and 400 um, cell at 120/40/20 um.
# Run from the project folder.  Honours SHARD=i/n (splits the five stills).
set -euo pipefail
cd "$(dirname "$0")/.."

BLENDER="${BLENDER:-blender}"
OUT="${OUT:-renders/m1}"
RES="${RES:-1280x720}"
SAMPLES="${SAMPLES:-256}"
DEVICE="${DEVICE:-OPTIX}"

# Each still: view:distance_um
ALL=("leaf:1500" "leaf:400" "cell:120" "cell:40" "cell:20")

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
  echo "shard ${SHARD}: no stills selected"
  exit 0
fi

echo "== micro_1: out=$OUT res=$RES samples=$SAMPLES device=$DEVICE shard=${SHARD:-all} =="
echo "stills: ${SELECTED[*]}"

for VIEW in leaf cell; do
  DISTS=()
  for item in "${SELECTED[@]}"; do
    v="${item%%:*}"
    d="${item##*:}"
    if [ "$v" = "$VIEW" ]; then
      DISTS+=("$d")
    fi
  done
  if [ "${#DISTS[@]}" -eq 0 ]; then
    continue
  fi
  $BLENDER -b --factory-startup --python-exit-code 1 \
    --python src/micro_render.py -- \
    --view "$VIEW" --dist "${DISTS[@]}" --out "$OUT" \
    --res "$RES" --samples "$SAMPLES" --device "$DEVICE"
done

# Measurements beside the brief targets (best effort; does not fail the job).
if [ -x ".venv/bin/python" ]; then PY=".venv/bin/python"; else PY="python3"; fi
if [ -d "$OUT" ]; then
  echo "== measure =="
  "$PY" src/measure.py --dir "$OUT" || true
fi
