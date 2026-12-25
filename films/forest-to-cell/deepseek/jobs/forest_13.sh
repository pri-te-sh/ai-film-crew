#!/usr/bin/env bash
# Forest job 13: canopy mist bank -> floor join look, exposure-only calibration.
# - version-4 work/dive_light.json; old versions ignored/removed.
# - one Blender process, one worker (no shards):
#   exposure-only calibration (max 4 rounds, 320x180 24 spp), errors never
#   stop final pictures; best-so-far JSON written every round
#   numpy ramp check frames 143..292 (veil/exposure/lights/look) fail >4%
#   final 14 frames into renders/f13: 143,158,172,186,205,222,240,250,258,
#   264,268,274,280,290 at 1280x720 96 spp; per-picture target numbers printed
#   motion check frames 240..245 at 640x360 into frames/f13move with
#   neighbour mean differences printed; measure.py at end.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p renders/f13 work frames/f13move
unset SHARD || true
if [ -x .venv/bin/python ]; then PY=.venv/bin/python; else PY=python3; fi
if [ -f work/dive_light.json ]; then
  VER="$("$PY" -c 'import json; print(json.load(open("work/dive_light.json")).get("version", "old"))' 2>/dev/null || echo old)"
  if [ "$VER" != "4" ]; then
    echo "ignoring old work/dive_light.json (version $VER != 4); removing it"
    rm -f work/dive_light.json
  fi
fi
"${BLENDER:?BLENDER environment variable is not set}" \
  -b --factory-startup --python-exit-code 1 \
  --python src/render.py -- \
  --asset valley --set f13 --out renders/f13 \
  --res 1280x720 --samples 96 --device OPTIX \
  --calibrate-dive --motion-check \
  --motion-out frames/f13move --motion-res 640x360 --motion-samples 64 \
  --shard ""
if [ -d renders/f13 ]; then
  "$PY" src/measure.py renders/f13 || true
fi
