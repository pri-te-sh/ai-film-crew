#!/usr/bin/env bash
# Forest job 17: e16 chosen; short 3-round 320x180 calibration ->
# work/dive_light_e16.json (base frozen exposure from work/dive_light.json),
# then 640x360/48 spp pictures -> renders/f17/ (18 frames), motion 214..219
# and 236..241 at 640x360 -> frames/f17move/.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p renders/f17 work frames/f17move
unset SHARD || true
export DIVE_VARIANT=e16
if [ -x .venv/bin/python ]; then PY=.venv/bin/python; else PY=python3; fi
rm -f work/dive_light_e16.json
"${BLENDER:?BLENDER environment variable is not set}" \
  -b --factory-startup --python-exit-code 1 \
  --python src/render.py -- \
  --asset valley --set f17 --out renders/f17 \
  --res 640x360 --samples 48 --device OPTIX \
  --calibrate-dive --motion-check \
  --motion-out frames/f17move --motion-res 640x360 --motion-samples 48 \
  --shard ""
if [ -d renders/f17 ]; then
  "$PY" src/measure.py renders/f17 || true
fi
