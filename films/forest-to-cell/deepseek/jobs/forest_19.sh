#!/usr/bin/env bash
# Forest job 19: copy round-2 best curve to work/dive_light_e16.json, freeze
# exposure keys 150..213, exposure-fit 222/231/240/245 (EXP_MAX 1.8), mist-gain
# fit 250..280, <=5 rounds at 320x180/24; then 640x360/48 pictures ->
# renders/f19/ (15 frames). Opening <=143 and jobs/valley_final.sh untouched.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p renders/f19 work
unset SHARD || true
export DIVE_VARIANT=e16
if [ -x .venv/bin/python ]; then PY=.venv/bin/python; else PY=python3; fi
if [ ! -f work/dive_light_e16_r2.json ]; then
  echo "ERROR: work/dive_light_e16_r2.json missing" >&2; exit 2
fi
cp -f work/dive_light_e16_r2.json work/dive_light_e16.json
"${BLENDER:?BLENDER environment variable is not set}" \
  -b --factory-startup --python-exit-code 1 \
  --python src/render.py -- \
  --asset valley --set f19 --out renders/f19 \
  --res 640x360 --samples 48 --device OPTIX \
  --calibrate-dive --shard ""
if [ -d renders/f19 ]; then
  "$PY" src/measure.py renders/f19 || true
fi
