#!/usr/bin/env bash
# Final valley film renderer: frames 1..282 at 1920x1080, 96 samples
# (128 samples for frames 1..143), output frames/valley/NNNN.png.
# Resumable (skips existing, temp then rename), SHARD=i/N (up to 4 shards,
# e.g. SHARD=1/4..4/4 or PARALLEL=4 to launch 4 workers), reads
# work/dive_light.json v4, NO calibration. Scene built once, persistent data;
# static camera data (24 mm, DOF off), only per-frame matrix/fog/exposure/lamp
# energy values that change; prints total/sync/BVH/sampling seconds separately.
set -euo pipefail
cd "$(dirname "$0")/.."

export DIVE_VARIANT="${DIVE_VARIANT:-e16}"
OUT="${OUT:-frames/valley}"
RES="${RES:-1920x1080}"
SAMPLES="${SAMPLES:-96}"
EARLY_SAMPLES="${EARLY_SAMPLES:-128}"
DEVICE="${DEVICE:-OPTIX}"
PARALLEL="${PARALLEL:-1}"
BLENDER_BIN="${BLENDER:?BLENDER environment variable is not set}"

if [ -n "${DIVE_VARIANT:-}" ]; then
  JSON="work/dive_light_${DIVE_VARIANT}.json"
else
  JSON="work/dive_light.json"
fi
if [ ! -f "$JSON" ]; then
  echo "ERROR: $JSON missing; run jobs/forest_17.sh calibration / choose variant first" >&2
  exit 2
fi
echo "== valley_final: DIVE_VARIANT=${DIVE_VARIANT:-none} curve=$JSON =="
mkdir -p "$OUT"

# Optional in-script parallel shards (up to 4); external SHARD=i/N also works.
if [ -z "${SHARD:-}" ] && [ "$PARALLEL" -gt 1 ] 2>/dev/null; then
  if [ "$PARALLEL" -gt 4 ]; then PARALLEL=4; fi
  echo "== valley_final: launching $PARALLEL parallel shards (SHARD=i/$PARALLEL) =="
  pids=()
  for i in $(seq 1 "$PARALLEL"); do
    SHARD="$i/$PARALLEL" PARALLEL=1 bash "$0" &
    pids+=("$!")
  done
  rc=0
  for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
  exit "$rc"
fi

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
  for idx in $(seq 0 "$(( ${LAST_FRAME:-282} - 1 ))"); do
    if [ $(( idx % SHARD_N )) -eq $(( SHARD_I - 1 )) ]; then
      SELECTED+=("$(( 1 + idx ))")
    fi
  done
else
  for idx in $(seq 0 "$(( ${LAST_FRAME:-282} - 1 ))"); do
    SELECTED+=("$(( 1 + idx ))")
  done
fi

if [ "${#SELECTED[@]}" -eq 0 ]; then
  echo "shard ${SHARD}: no frames selected"
  exit 0
fi

echo "== valley_final: frames ${SELECTED[0]}..${SELECTED[-1]} n=${#SELECTED[@]} out=$OUT res=$RES samples=$SAMPLES early=$EARLY_SAMPLES device=$DEVICE shard=${SHARD:-none} =="
"$BLENDER_BIN" -b --factory-startup --python-exit-code 1 \
  --python src/valley_render.py -- \
  --frames "${SELECTED[@]}" \
  --out "$OUT" --res "$RES" --samples "$SAMPLES" \
  --early-samples "$EARLY_SAMPLES" --device "$DEVICE" --skip-existing
echo "== valley_final done =="
