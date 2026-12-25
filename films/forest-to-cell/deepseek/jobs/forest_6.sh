#!/usr/bin/env bash
# Forest job 6: trunk checks near_trunk/bark_1m then valley frames 1,72,143,
# 172,186,205,222,240,258.  Renders/f6/, 1280x720, 192 samples, OPTIX.
# Honours SHARD=i/n for the valley frames (tree checks on shard 1; existing
# frames are skipped); runs measure.py at the end.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p renders/f6
SHARD_VAL="${SHARD:-}"
run_tree() {
  "${BLENDER:?BLENDER environment variable is not set}" \
    -b --factory-startup --python-exit-code 1 \
    --python src/render.py -- \
    --asset tree --set f6 --out renders/f6 \
    --res 1280x720 --samples 192 --device OPTIX "$@"
}
run_valley() {
  "${BLENDER:?BLENDER environment variable is not set}" \
    -b --factory-startup --python-exit-code 1 \
    --python src/render.py -- \
    --asset valley --set f6 --out renders/f6 \
    --res 1280x720 --samples 192 --device OPTIX "$@"
}
if [ -n "$SHARD_VAL" ]; then
  i="${SHARD_VAL%%/*}"
  if [ "$i" = "1" ]; then
    run_tree
  fi
  run_valley --shard "$SHARD_VAL"
else
  run_tree
  run_valley
fi
if [ -x .venv/bin/python ]; then PY=.venv/bin/python; else PY=python3; fi
if [ -d renders/f6 ]; then
  "$PY" src/measure.py renders/f6 || true
fi
