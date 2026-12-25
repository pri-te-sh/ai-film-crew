#!/usr/bin/env bash
# Forest job 5: A tree checks in renders/f5/ then B opening valley frames.
# Tree checks: near_whole, all_three, bark_1m, near_trunk.
# Valley: path.py camera at frames 1, 72, 143, 186, 222, 258.
# 1280x720, 192 samples, OPTIX.  Honours SHARD=i/n for the valley frames
# (tree checks run on shard 1; completed files are skipped).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p renders/f5
SHARD_VAL="${SHARD:-}"
run_tree() {
  "${BLENDER:?BLENDER environment variable is not set}" \
    -b --factory-startup --python-exit-code 1 \
    --python src/render.py -- \
    --asset tree --set f5 --out renders/f5 \
    --res 1280x720 --samples 192 --device OPTIX "$@"
}
run_valley() {
  "${BLENDER:?BLENDER environment variable is not set}" \
    -b --factory-startup --python-exit-code 1 \
    --python src/render.py -- \
    --asset valley --set f5 --out renders/f5 \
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
if [ -d renders/f5 ]; then
  "$PY" src/measure.py renders/f5 || true
fi
