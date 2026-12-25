#!/usr/bin/env bash
# Forest job 4: near / mid / far trees, detailed bark, all_three, wood inside.
# Renders to renders/f4/: near_whole.png, near_crown.png, near_trunk.png,
# bark_1m.png, all_three.png, far_group.png, wood_inside.png.
# 1280x720, 192 samples, OPTIX. Honours SHARD=i/n over the seven views.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p renders/f4
SHARD_ARG=()
if [ -n "${SHARD:-}" ]; then
  SHARD_ARG=(--shard "$SHARD")
fi
"${BLENDER:?BLENDER environment variable is not set}" \
  -b --factory-startup --python-exit-code 1 \
  --python src/render.py -- \
  --asset tree \
  --set f4 \
  --out renders/f4 \
  --res 1280x720 \
  --samples 192 \
  --device OPTIX \
  "${SHARD_ARG[@]}"
