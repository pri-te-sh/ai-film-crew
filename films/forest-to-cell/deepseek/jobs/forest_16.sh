#!/usr/bin/env bash
# Forest job 16: quick VARIANT test (sun elevation 10/16/24, same azimuth).
# One scene build; per variant 3-round 320x180/24 exposure(median20)+ratio(P9545)
# calibration (denoise off) -> work/dive_light_e10/e16/e24.json, then frames
# 186,205,222,240 at 640x360/32 spp -> renders/f16/e10_0186.png etc.
# Does NOT touch work/dive_light.json (film settings unchanged until choice).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p renders/f16 work
unset SHARD || true
if [ -x .venv/bin/python ]; then PY=.venv/bin/python; else PY=python3; fi
"${BLENDER:?BLENDER environment variable is not set}" \
  -b --factory-startup --python-exit-code 1 \
  --python src/render.py -- \
  --asset valley --set f16 --out renders/f16 \
  --res 1280x720 --samples 96 --device OPTIX \
  --variant-test --shard ""
