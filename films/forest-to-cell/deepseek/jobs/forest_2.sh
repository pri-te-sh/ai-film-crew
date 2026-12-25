#!/usr/bin/env bash
# Forest job 2: dense three-level conifer bough + light version.
# Renders to renders/f2/: whole bough from above at 1.6 m, 40 cm close-up,
# 60 cm from below against the light, and light version beside the full one
# at 1.6 m.  1280x720, 192 samples, OPTIX.  Honours SHARD=i/n.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p renders/f2
SHARD_ARG=()
if [ -n "${SHARD:-}" ]; then
  SHARD_ARG=(--shard "$SHARD")
fi
"${BLENDER:?BLENDER environment variable is not set}" \
  -b --factory-startup --python-exit-code 1 \
  --python src/render.py -- \
  --asset bough \
  --set f2 \
  --out renders/f2 \
  --res 1280x720 \
  --samples 192 \
  --device OPTIX \
  "${SHARD_ARG[@]}"
