#!/usr/bin/env bash
# Final floor film render: frames 262..(A+14) at 1920x1080, 128 samples
# (A = first frame where the leaf outline has left the picture; from join.py).
# Output frames/floor/NNNN.png, resumable (skips existing, temp then rename).
# Honours SHARD=i/N or PARALLEL=N (launches N shards like valley_final.sh);
# reads work/floor_light.json (and work/floor_mist.json if present); no
# light calibration. Renderer prints seconds per frame (render=..s).
set -euo pipefail
cd "$(dirname "$0")/.."

OUT="${OUT:-frames/floor}"
RES="${RES:-1920x1080}"
SAMPLES="${SAMPLES:-128}"
DEVICE="${DEVICE:-OPTIX}"
PARALLEL="${PARALLEL:-1}"
BLENDER_BIN="${BLENDER:?BLENDER environment variable is not set}"

if [ ! -f "work/floor_light.json" ]; then
  echo "ERROR: work/floor_light.json missing; run calibration (jobs/moss_6.sh) first" >&2
  exit 2
fi
mkdir -p "$OUT"
if [ -x ".venv/bin/python" ]; then PY=".venv/bin/python"; else PY="python3"; fi
LAST_FRAME="$("$PY" -c "import sys; sys.path.insert(0,'src'); import join; print(join.join_A()+14)" 2>/dev/null || echo 856)"
N_FRAMES=$(( LAST_FRAME - 262 ))

# Optional in-script parallel shards (up to 4); external SHARD=i/N also works.
if [ -z "${SHARD:-}" ] && [ "$PARALLEL" -gt 1 ] 2>/dev/null; then
  if [ "$PARALLEL" -gt 4 ]; then PARALLEL=4; fi
  echo "== floor_final: launching $PARALLEL parallel shards (SHARD=i/$PARALLEL) =="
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
  for idx in $(seq 0 "$N_FRAMES"); do
    if [ $(( idx % SHARD_N )) -eq $(( SHARD_I - 1 )) ]; then
      SELECTED+=("$(( 262 + idx ))")
    fi
  done
else
  for idx in $(seq 0 "$N_FRAMES"); do
    SELECTED+=("$(( 262 + idx ))")
  done
fi

if [ "${#SELECTED[@]}" -eq 0 ]; then
  echo "shard ${SHARD}: no frames selected"
  exit 0
fi

echo "== floor_final: frames ${SELECTED[0]}..${SELECTED[-1]} n=${#SELECTED[@]} last=$LAST_FRAME out=$OUT res=$RES samples=$SAMPLES device=$DEVICE shard=${SHARD:-none} =="
"$BLENDER_BIN" -b --factory-startup --python-exit-code 1 \
  --python src/floor_render.py -- \
  --frames "${SELECTED[@]}" \
  --out "$OUT" --res "$RES" --samples "$SAMPLES" --device "$DEVICE" \
  --skip-existing --plain-frames
echo "== floor_final done =="
