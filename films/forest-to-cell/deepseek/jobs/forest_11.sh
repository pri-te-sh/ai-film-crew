#!/usr/bin/env bash
# Forest job 11: best-round calibration + final pictures + motion check.
# - version-3 work/dive_light.json; old versions ignored/removed.
# - one Blender process, one worker (no shards):
#   proof all 3 knobs (no-effect knob stops; key limits clamp+warn+continue)
#   start from round-3 values of job 10 (printed), fit at 320x180 24 spp
#   best-so-far JSON written after every round + all keys printed
#   172/205 P95 ignored; 205 lowered via sun B then exposure; median <=3 all
#   numpy ramp check frames 140..260 fail >4% range step
#   jump check 150/200/201/250 at 480x270, mean diff 200/201 printed
#   final 15 frames (13 + 270,280) at 1280x720 96 spp into renders/f11
#   motion check 143..148 and 200..205 at 640x360 into frames/f11move,
#   neighbour mean differences printed.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p renders/f11 work frames/f11move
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
  --asset valley --set f11 --out renders/f11 \
  --res 1280x720 --samples 96 --device OPTIX \
  --calibrate-dive --motion-check \
  --motion-out frames/f11move --motion-res 640x360 --motion-samples 64 \
  --shard ""
if [ -d renders/f11 ]; then
  "$PY" src/measure.py renders/f11 || true
fi
