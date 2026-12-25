#!/usr/bin/env bash
# Forest job 14: fix frames 144..244 (unified sun + stronger blue fill, depth
# haze, dark terrain) while keeping 1..143 and 245..292 frozen.
# - migrates v4 JSON exposure (frozen <=143 / >=245 preserved) to v5;
# - exposure-only calibration max 4 rounds at 320x180/24, best JSON each round,
#   errors never stop final pictures; ramp check 143..292 <=4% step;
# - final 14 frames -> renders/f14: 143,150,158,165,172,179,186,195,205,213,
#   222,231,240,245 at 1280x720 96 spp; per-picture target numbers printed;
# - motion check 183..188 at 640x360 -> frames/f14move, neighbour diffs printed.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p renders/f14 work frames/f14move
unset SHARD || true
if [ -x .venv/bin/python ]; then PY=.venv/bin/python; else PY=python3; fi
if [ -f work/dive_light.json ]; then
  VER="$("$PY" -c 'import json; print(json.load(open("work/dive_light.json")).get("version", "old"))' 2>/dev/null || echo old)"
  if [ "$VER" != "5" ] && [ "$VER" != "4" ]; then
    echo "ignoring old work/dive_light.json (version $VER not 4/5); removing it"
    rm -f work/dive_light.json
  fi
fi
"${BLENDER:?BLENDER environment variable is not set}" \
  -b --factory-startup --python-exit-code 1 \
  --python src/render.py -- \
  --asset valley --set f14 --out renders/f14 \
  --res 1280x720 --samples 96 --device OPTIX \
  --calibrate-dive --motion-check \
  --motion-out frames/f14move --motion-res 640x360 --motion-samples 64 \
  --shard ""
if [ -d renders/f14 ]; then
  "$PY" src/measure.py renders/f14 || true
fi
