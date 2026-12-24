#!/usr/bin/env bash
set -euo pipefail

# Final production render job for the metre-scale forest + moss film (Beats 1-4).
# Frame 1 to frame_for_distance(2.5 mm) + 12 (computed dynamically from src/path.py),
# 1920x1080, 128 samples with adaptive sampling (noise threshold 0.02), OIDN albedo+normal,
# motion blur shutter 0.5, 8-bit PNG with dither 1.0, atomic temp-write + rename,
# skips frames already on disk, honours SHARD and BLENDER, accepts overrides:
#   --frame-start N --frame-end N --frame-step N --samples N
# Output: renders/final/forest/
# Run from forest-zoom/ directory.

BLENDER="${BLENDER:-blender}"
DEVICE="${DEVICE:-OPTIX}"
SHARD="${SHARD:-1/1}"
OUT_DIR="renders/final/forest"

DEFAULT_END="$(python3 -c 'import math, sys; sys.path.insert(0, "src"); import path; print(int(math.ceil(path.frame_for_distance(0.0025))) + 12)')"

echo "=== [final_forest] Final 1080p render: frames 1..${DEFAULT_END} (1920x1080, 128s, thresh=0.02, shutter=0.5, dither=1.0, shard=${SHARD}, ${DEVICE}) -> ${OUT_DIR} ==="
"$BLENDER" -b --factory-startup --python-exit-code 1 --python src/render.py -- \
    --stage forest \
    --frame-start 1 \
    --frame-end "$DEFAULT_END" \
    --frame-step 1 \
    --shard "$SHARD" \
    --res 1920x1080 \
    --samples 128 \
    --adaptive-threshold 0.02 \
    --dither 1.0 \
    --sky-mult 1.0 \
    --sun-mult 1.0 \
    --device "$DEVICE" \
    --motion-blur \
    --shutter 0.5 \
    --out "$OUT_DIR" \
    "$@"
