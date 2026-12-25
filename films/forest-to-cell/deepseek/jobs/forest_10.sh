#!/usr/bin/env bash
# Forest job 10: dive light fix + self-calibrating three-unknown curve.
# - version-2 work/dive_light.json; old versions are ignored/deleted.
# - one Blender process, one worker (no shards):
#   proof frame258 skyfill 1 vs20 (median must change >=2 points)
#   calibrate 6 frames at 320x180 / 24 samples (<=6 update rounds, skyfill
#   for median, sun B factor (0.3..1.5) for P95, exposure (-0.6..+0.8) rest)
#   numpy ramp check prints frames 140..260 and fails >4% range step
#   jump check frames 150,200,201,250 at 480x270, mean diff 200/201 printed
#   final 13 frames at 1280x720 / 96 samples into renders/f10
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p renders/f10 work
unset SHARD || true
if [ -x .venv/bin/python ]; then PY=.venv/bin/python; else PY=python3; fi
if [ -f work/dive_light.json ]; then
  VER="$("$PY" -c 'import json; print(json.load(open("work/dive_light.json")).get("version", "old"))' 2>/dev/null || echo old)"
  if [ "$VER" != "2" ]; then
    echo "ignoring old work/dive_light.json (version $VER != 2); removing it"
    rm -f work/dive_light.json
  fi
fi
"${BLENDER:?BLENDER environment variable is not set}" \
  -b --factory-startup --python-exit-code 1 \
  --python src/render.py -- \
  --asset valley --set f10 --out renders/f10 \
  --res 1280x720 --samples 96 --device OPTIX \
  --calibrate-dive --shard ""
if [ -d renders/f10 ]; then
  "$PY" src/measure.py renders/f10 || true
fi
