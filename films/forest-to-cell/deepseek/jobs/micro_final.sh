#!/usr/bin/env bash
# Final micro film render: 1920x1080, frames from the first frame where
# join.py gives our scene weight > 0 minus 6 frames of margin to frame 1104.
# Starts at frame 816 now (printed); ends 1104.  Output frames/micro/NNNN.png,
# resumable (skips good existing files, removes broken ones, temp then rename),
# SHARD=i/N, persistent data in memory, no calibration (reads
# work/micro_match.json exposure/colour-gain fade).
#
# Samples = 128 (chosen from 96-160): enough for the moving translucent cell
# walls, thin swaying strands, drifting specks and OIDN albedo without
# temporal flicker; matches floor_final.sh's 128 and stays inside the <40 s
# per-frame target at 1920x1080.  96 can shimmer on thin threads; 160 costs
# more with little visible gain after OIDN.
set -euo pipefail
cd "$(dirname "$0")/.."

OUT="${OUT:-frames/micro}"
RES="${RES:-1920x1080}"
SAMPLES="${SAMPLES:-128}"
DEVICE="${DEVICE:-OPTIX}"
BLENDER_BIN="${BLENDER:?BLENDER environment variable is not set}"
MATCH_JSON="${MATCH_JSON:-work/micro_match.json}"
END_FRAME=1104

if [ ! -f "$MATCH_JSON" ]; then
  echo "ERROR: $MATCH_JSON missing; run calibration (jobs/micro_7.sh) first" >&2
  exit 2
fi
if [ -x ".venv/bin/python" ]; then PY=".venv/bin/python"; else PY="python3"; fi
mkdir -p "$OUT"

# fixed film start frame 816 (print it)
FIRST_W=824
START_FRAME=816
START_DIST="$("$PY" -c "import sys; sys.path.insert(0,'src'); import path; print(f'{path.state($START_FRAME).distance*1e3:.3f}')")"

MOD=1; REM=0
if [ -n "${SHARD:-}" ]; then
  IFS='/' read -r SHARD_I SHARD_N <<< "$SHARD"
  if [ -z "${SHARD_N:-}" ] || [ "$SHARD_N" -lt 1 ] 2>/dev/null; then
    echo "bad SHARD='$SHARD' (expected i/n)" >&2; exit 2
  fi
  if [ "$SHARD_I" -lt 1 ] || [ "$SHARD_I" -gt "$SHARD_N" ]; then
    echo "bad SHARD='$SHARD' (need 1 <= i <= n)" >&2; exit 2
  fi
  MOD=$SHARD_N; REM=$((SHARD_I - 1))
fi

echo "== micro_final: out=$OUT frames=$START_FRAME..$END_FRAME res=$RES samples=$SAMPLES device=$DEVICE shard=${SHARD:-none} =="
echo "== range: start=$START_FRAME (fixed, ${START_DIST}mm); end=$END_FRAME =="
echo "== samples=$SAMPLES (96-160 range; 128+OIDN avoids flicker on threads/walls; <40 s/frame target); persistent_data=on; match=$MATCH_JSON =="

# remove broken existing files in this shard and list frames needing render
NEED="$("$PY" src/micro_match.py --prepare-range "$OUT" "$START_FRAME" "$END_FRAME" "$MOD" "$REM")"
if [ -z "$NEED" ]; then
  echo "== all selected frames already exist and are good =="
  exit 0
fi
echo "== rendering $(awk -F, '{print NF}' <<< "$NEED") frames: $NEED =="
"$BLENDER_BIN" -b --factory-startup --python-exit-code 1 \
  --python src/micro_render.py -- \
  --frames "$NEED" --out "$OUT" --res "$RES" --samples "$SAMPLES" \
  --device "$DEVICE" --match "$MATCH_JSON"

# blank / broken picture guard (P95 < 5% or P5 > 95% => error)
if ! "$PY" src/micro_match.py --validate-range "$OUT" "$START_FRAME" "$END_FRAME" "$MOD" "$REM"; then
  echo "ERROR: blank or broken micro frame detected; stopping" >&2
  exit 1
fi
echo "== micro_final done =="
