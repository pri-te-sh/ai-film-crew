#!/usr/bin/env bash
# Forest job 12: same as forest_11 but f-string safe, no proof renders,
# calibration wrapped so final pictures always render with best/start values.
# - version-3 work/dive_light.json; old versions ignored/removed.
# - one Blender process, one worker (no shards):
#   start from round-3 values (printed), fit at 320x180 24 spp; 172/205 P95
#   ignored; 205 lowered via sun B then exposure; limits clamp+warn+continue;
#   best-so-far JSON written after every round + all keys printed
#   numpy ramp check frames 140..260 fail >4% range step
#   jump check 150/200/201/250 at 480x270, mean diff 200/201 printed
#   final 15 frames (13 + 270,280) at 1280x720 96 spp into renders/f12
#   motion check 143..148 and 200..205 at 640x360 into frames/f12move.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p renders/f12 work frames/f12move
unset SHARD || true
if [ -x .venv/bin/python ]; then PY=.venv/bin/python; else PY=python3; fi
if [ -f work/dive_light.json ]; then
  VER="$("$PY" -c 'import json; print(json.load(open("work/dive_light.json")).get("version", "old"))' 2>/dev/null || echo old)"
  if [ "$VER" != "3" ]; then
    echo "ignoring old work/dive_light.json (version $VER != 3); removing it"
    rm -f work/dive_light.json
  fi
fi
"${BLENDER:?BLENDER environment variable is not set}" \
  -b --factory-startup --python-exit-code 1 \
  --python src/render.py -- \
  --asset valley --set f12 --out renders/f12 \
  --res 1280x720 --samples 96 --device OPTIX \
  --calibrate-dive --motion-check \
  --motion-out frames/f12move --motion-res 640x360 --motion-samples 64 \
  --shard ""
if [ -d renders/f12 ]; then
  "$PY" src/measure.py renders/f12 || true
fi
