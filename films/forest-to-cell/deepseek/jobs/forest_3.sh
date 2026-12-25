#!/usr/bin/env bash
# Forest job 3: near / mid / far trees.
# Renders to renders/f3/: near_whole.png, near_crown.png, near_trunk.png,
# mid_vs_near.png, far_vs_mid.png, far_group.png. 1280x720, 192 samples,
# OPTIX.  Honours SHARD=i/n by splitting the six views contiguously.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p renders/f3
SHARD_ARG=()
if [ -n "${SHARD:-}" ]; then
  SHARD_ARG=(--shard "$SHARD")
fi
"${BLENDER:?BLENDER environment variable is not set}" \
  -b --factory-startup --python-exit-code 1 \
  --python src/render.py -- \
  --asset tree \
  --set f3 \
  --out renders/f3 \
  --res 1280x720 \
  --samples 192 \
  --device OPTIX \
  "${SHARD_ARG[@]}"
