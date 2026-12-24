#!/usr/bin/env bash
set -euo pipefail

# Final production cloud GPU job for Beats 5 & 6 (Linux, Blender 5.2.3, OPTIX, RTX PRO 6000)
# Run from forest-zoom/ directory.
# - 1920x1080, 256 samples, adaptive threshold 0.015, motion blur 0.5 (180-deg shutter)
# - OpenImageDenoise with RGB_ALBEDO_NORMAL, 8-bit PNG with dither 1.0
# - Dynamic --auto-range from src/path.py (never hard-coded; 12-frame overlap around 150 um)
# - Skips existing frames, writes atomically via .tmp.png + rename, honours SHARD env var
# - Passes any extra CLI args (e.g. --chl-dark 0.85 --warmth 0.12 --veil 0.0) straight to micro_render.py
BLENDER="${BLENDER:-blender}"

echo "=== [final_micro] SHARD=${SHARD:-1/1} | Beat 5 leaf (1920x1080, 256 spp) -> renders/final/micro/ ==="
"$BLENDER" -b --factory-startup --python-exit-code 1 --python src/micro_render.py -- \
    --stage leaf \
    --auto-range \
    --leaf-start-um 4000 \
    --handover-um 150 \
    --overlap-half 6 \
    --prefix leaf_ \
    --res 1920x1080 \
    --samples 112 \
    --adaptive-threshold 0.015 \
    --dither 1.0 \
    --device OPTIX \
    --backlight-ev 0.0 \
    --motion-blur \
    --shutter 0.5 \
    --max-seconds 14400 \
    --out renders/final/micro \
    ${@+"$@"}

echo "=== [final_micro] SHARD=${SHARD:-1/1} | Beat 6 cell (1920x1080, 256 spp) -> renders/final/micro/ ==="
"$BLENDER" -b --factory-startup --python-exit-code 1 --python src/micro_render.py -- \
    --stage cell \
    --auto-range \
    --handover-um 150 \
    --overlap-half 6 \
    --prefix cell_ \
    --res 1920x1080 \
    --samples 112 \
    --adaptive-threshold 0.015 \
    --dither 1.0 \
    --device OPTIX \
    --backlight-ev 0.0 \
    --motion-blur \
    --shutter 0.5 \
    --max-seconds 14400 \
    --out renders/final/micro \
    ${@+"$@"}
