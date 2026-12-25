#!/usr/bin/env bash
# Forest job 15: unified sun/fill through mist (fix 1 until 266, 0 at 278),
# stronger sun/fill ratio (initial 3x: sun54/fill7.2; calibration fits ratio
# 1.5..6x + exposure), haze fades 232..262. Frozen <=143 and >=278.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p renders/f15 work frames/f15move
unset SHARD || true
if [ -x .venv/bin/python ]; then PY=.venv/bin/python; else PY=python3; fi
if [ -f work/dive_light.json ]; then
  VER="$("$PY" -c 'import json; print(json.load(open("work/dive_light.json")).get("version", "old"))' 2>/dev/null || echo old)"
  if [ "$VER" != "6" ] && [ "$VER" != "5" ]; then
    echo "ignoring old work/dive_light.json (version $VER not 5/6); removing it"
    rm -f work/dive_light.json
  fi
fi
"${BLENDER:?BLENDER environment variable is not set}" \
  -b --factory-startup --python-exit-code 1 \
  --python src/render.py -- \
  --asset valley --set f15 --out renders/f15 \
  --res 1280x720 --samples 96 --device OPTIX \
  --calibrate-dive --motion-check \
  --motion-out frames/f15move --motion-res 640x360 --motion-samples 64 \
  --shard ""
if [ -d renders/f15 ]; then
  "$PY" src/measure.py renders/f15 || true
fi
