#!/usr/bin/env bash
# Forest job 9: dive light + plants/ground, self-calibrating sky fill.
# - one Blender process, one worker (no SHARD): work/dive_light.json is
#   created by rendering 172/205/240/258/290/330 at 480x270, 32 samples and
#   secant-tuning sky-fill keys (max 5 rounds) + exposure remainder (<=+0.8),
#   then the 13 valley frames render at 1280x720, 96 samples into renders/f9.
# - if work/dive_light.json already exists calibration is skipped and the
#   curve is read from the JSON (a missing JSON with no calibration is a
#   clear error).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p renders/f9 work
unset SHARD || true
"${BLENDER:?BLENDER environment variable is not set}" \
  -b --factory-startup --python-exit-code 1 \
  --python src/render.py -- \
  --asset valley --set f9 --out renders/f9 \
  --res 1280x720 --samples 96 --device OPTIX \
  --calibrate-dive --shard ""
if [ -x .venv/bin/python ]; then PY=.venv/bin/python; else PY=python3; fi
if [ -d renders/f9 ]; then
  "$PY" src/measure.py renders/f9 || true
fi
