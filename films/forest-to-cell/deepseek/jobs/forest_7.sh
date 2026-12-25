#!/usr/bin/env bash
# Forest job 7: opening valley path frames 1,72,143,172,186,205,222,240,
# 258,290,330 into renders/f7/, 1280x720, 192 samples, OPTIX.
# Uses src/forest_scene.py build(scene, near_floor=True); honours SHARD=i/n
# over the eleven frames (existing frames skipped); runs measure.py at end.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p renders/f7
SHARD_ARG=()
if [ -n "${SHARD:-}" ]; then
  SHARD_ARG=(--shard "$SHARD")
fi
"${BLENDER:?BLENDER environment variable is not set}" \
  -b --factory-startup --python-exit-code 1 \
  --python src/render.py -- \
  --asset valley --set f7 --out renders/f7 \
  --res 1280x720 --samples 192 --device OPTIX \
  "${SHARD_ARG[@]}"
if [ -x .venv/bin/python ]; then PY=.venv/bin/python; else PY=python3; fi
if [ -d renders/f7 ]; then
  "$PY" src/measure.py renders/f7 || true
fi
