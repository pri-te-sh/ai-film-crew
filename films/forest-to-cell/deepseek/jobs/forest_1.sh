#!/usr/bin/env bash
# Forest job 1: one conifer bough asset.
# Renders three boughs (seeds 11, 29, 47) side by side at 1.5 m and each at
# 40 cm close-up to renders/f1/, 1280x720, 192 samples, OPTIX.
# Honours SHARD=i/n by splitting the four views into n contiguous shards.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p renders/f1
SHARD_ARG=()
if [ -n "${SHARD:-}" ]; then
  SHARD_ARG=(--shard "$SHARD")
fi
"${BLENDER:?BLENDER environment variable is not set}" \
  -b --factory-startup --python-exit-code 1 \
  --python src/render.py -- \
  --asset bough \
  --out renders/f1 \
  --res 1280x720 \
  --samples 192 \
  --device OPTIX \
  --set f1 \
  "${SHARD_ARG[@]}"
