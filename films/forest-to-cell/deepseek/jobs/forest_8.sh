#!/usr/bin/env bash
# Forest job 8: valley frames 1,72,143,158,172,186,205,222,240,258,290,310,
# 330 into renders/f8/, 1280x720, 128 samples, OPTIX, with light-linked suns.
# Uses src/forest_scene.py build(scene, near_floor=True); honours SHARD=i/n
# over the 13 frames (existing frames skipped); runs measure.py at end.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p renders/f8
SHARD_ARG=()
if [ -n "${SHARD:-}" ]; then
  SHARD_ARG=(--shard "$SHARD")
fi
"${BLENDER:?BLENDER environment variable is not set}" \
  -b --factory-startup --python-exit-code 1 \
  --python src/render.py -- \
  --asset valley --set f8 --out renders/f8 \
  --res 1280x720 --samples 128 --device OPTIX \
  "${SHARD_ARG[@]}"
if [ -x .venv/bin/python ]; then PY=.venv/bin/python; else PY=python3; fi
if [ -d renders/f8 ]; then
  "$PY" src/measure.py renders/f8 || true
fi
