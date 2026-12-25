#!/usr/bin/env bash
# Forest job 18: e16 exposure-only (plus mist gain at 258-280) recalibration
# from existing work/dive_light_e16.json (old JSON copied first), max 8 rounds
# at 320x180/24; then 640x360/48 pictures -> renders/f18/ (16 frames).
# Prints median and mean RGB per picture. Does NOT edit valley_final.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p renders/f18 work
unset SHARD || true
export DIVE_VARIANT=e16
if [ -x .venv/bin/python ]; then PY=.venv/bin/python; else PY=python3; fi
"${BLENDER:?BLENDER environment variable is not set}" \
  -b --factory-startup --python-exit-code 1 \
  --python src/render.py -- \
  --asset valley --set f18 --out renders/f18 \
  --res 640x360 --samples 48 --device OPTIX \
  --calibrate-dive --shard ""
if [ -d renders/f18 ]; then
  "$PY" src/measure.py renders/f18 || true
fi
