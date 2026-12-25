#!/usr/bin/env bash
# Beat 5/6 pass 10: one continuous Voronoi sheet net + calm midrib.
# Blend frames 826,829,832,835,838,842,846,850 into renders/m10/ at 960x540
# (reuse floor pictures from renders/m9 if present), plus motion frames
# 836..842 blended at 640x360 with neighbour mean differences.
set -uo pipefail
cd "$(dirname "$0")/.."

OUT="${OUT:-renders/m10}"
BLEND_RES="${BLEND_RES:-960x540}"
BLEND_SAMPLES="${BLEND_SAMPLES:-96}"
MOTION_RES="${MOTION_RES:-640x360}"
MOTION_SAMPLES="${MOTION_SAMPLES:-64}"
DEVICE="${DEVICE:-OPTIX}"
MATCH_JSON="${MATCH_JSON:-work/micro_match.json}"
FADE_DIR="${FADE_DIR:-frames/micro_fade10}"
MOTION_DIR="${MOTION_DIR:-frames/micro_motion10}"
M9="${M9:-renders/m9}"
FLOOR_BLEND="$OUT/_floor_blend"
FLOOR_MOSS="$OUT/_floor_moss"
FLOOR_MOTION="$OUT/_floor_motion"
JOIN_DIR="$OUT/_join_tmp"
MOTION_JOIN="$OUT/_motion_join"
BLENDER_BIN="${BLENDER:-}"

if [ -x ".venv/bin/python" ]; then PY=".venv/bin/python"; else PY="python3"; fi
mkdir -p "$OUT" "$FLOOR_BLEND" "$FLOOR_MOSS" "$FLOOR_MOTION" "$JOIN_DIR" "$MOTION_JOIN" "$FADE_DIR" "$MOTION_DIR" work

BLEND_FRAMES=(826 829 832 835 838 842 846 850)
MOTION_FRAMES=(836 837 838 839 840 841 842)
echo "== micro_10: out=$OUT blend frames ${BLEND_FRAMES[*]} @ ${BLEND_RES}/${BLEND_SAMPLES}; motion frames 836..842 @ ${MOTION_RES}/${MOTION_SAMPLES} =="
if [ -f "$MATCH_JSON" ]; then echo "== calibration frozen: using $MATCH_JSON =="; else echo "[micro_10] WARNING missing $MATCH_JSON; rendering without match correction"; fi

# ---- reuse floor pictures from renders/m9 if there, else render floor side ----
NEED_FL=()
for f in "${BLEND_FRAMES[@]}"; do
  ff="$(printf '%04d' "$f").png"
  if [ -f "$M9/floor_$ff" ]; then cp -f "$M9/floor_$ff" "$OUT/floor_$ff"
  elif [ -f "$M9/${ff}" ]; then cp -f "$M9/${ff}" "$OUT/floor_$ff"
  else NEED_FL+=("$f"); fi
done
if [ "${#NEED_FL[@]}" -gt 0 ] && [ -n "$BLENDER_BIN" ]; then
  echo "== floor blend frames ${NEED_FL[*]} at ${BLEND_RES}/${BLEND_SAMPLES} =="
  "$BLENDER_BIN" -b --factory-startup --python-exit-code 1 \
    --python src/floor_render.py -- \
    --frames "${NEED_FL[@]}" --out "$FLOOR_BLEND" \
    --res "$BLEND_RES" --samples "$BLEND_SAMPLES" --device "$DEVICE" \
    --plain-frames --skip-existing || echo "[micro_10] WARNING floor blend render failed"
fi
for f in "${BLEND_FRAMES[@]}"; do
  ff="$(printf '%04d' "$f").png"
  if [ ! -f "$OUT/floor_$ff" ] && [ -f "$FLOOR_BLEND/$ff" ]; then cp -f "$FLOOR_BLEND/$ff" "$OUT/floor_$ff"; fi
  if [ -f "$OUT/floor_$ff" ]; then cp -f "$OUT/floor_$ff" "$FLOOR_MOSS/$ff"; fi
done

BLEND_SPEC="$(IFS=,; echo "${BLEND_FRAMES[*]}")"
if [ -n "$BLENDER_BIN" ]; then
  MATCH_ARG=()
  [ -f "$MATCH_JSON" ] && MATCH_ARG=(--match "$MATCH_JSON")
  "$BLENDER_BIN" -b --factory-startup --python-exit-code 1 \
    --python src/micro_render.py -- \
    --frames "$BLEND_SPEC" --out "$FADE_DIR" \
    --res "$BLEND_RES" --samples "$BLEND_SAMPLES" --device "$DEVICE" \
    "${MATCH_ARG[@]}" || echo "[micro_10] WARNING our blend frame render failed"
fi
echo "== join.py blends (${BLEND_FRAMES[*]}) =="
"$PY" src/join.py --moss "$FLOOR_MOSS" --rgba "$FADE_DIR" \
  --opaque "$FADE_DIR" --out "$JOIN_DIR" --frames "${BLEND_FRAMES[@]}" \
  || echo "[micro_10] WARNING join.py blend failed; using our frames as fallback"
for f in "${BLEND_FRAMES[@]}"; do
  ff="$(printf '%04d' "$f").png"
  dst="$OUT/blend_$ff"; jsrc="$JOIN_DIR/$ff"; osrc="$FADE_DIR/$ff"
  if [ -f "$jsrc" ]; then cp -f "$jsrc" "$dst"; echo "[micro_10] blend -> $dst"
  elif [ -f "$osrc" ]; then cp -f "$osrc" "$dst"; echo "[micro_10] blend fallback -> $dst"
  else echo "[micro_10] WARNING missing blend $f"; fi
done

# ---- motion frames 836..842 at 640x360 ----
MOTION_SPEC="$(IFS=,; echo "${MOTION_FRAMES[*]}")"
NEED_MF=()
for f in "${MOTION_FRAMES[@]}"; do
  ff="$(printf '%04d' "$f").png"
  if [ -f "$M9/_floor_motion/$ff" ]; then cp -f "$M9/_floor_motion/$ff" "$FLOOR_MOTION/$ff"
  elif [ -f "$M9/floor_$ff" ]; then cp -f "$M9/floor_$ff" "$FLOOR_MOTION/$ff"
  elif [ ! -f "$FLOOR_MOTION/$ff" ]; then NEED_MF+=("$f"); fi
done
if [ "${#NEED_MF[@]}" -gt 0 ] && [ -n "$BLENDER_BIN" ]; then
  echo "== floor motion frames ${NEED_MF[*]} at ${MOTION_RES}/${MOTION_SAMPLES} =="
  "$BLENDER_BIN" -b --factory-startup --python-exit-code 1 \
    --python src/floor_render.py -- \
    --frames "${NEED_MF[@]}" --out "$FLOOR_MOTION" \
    --res "$MOTION_RES" --samples "$MOTION_SAMPLES" --device "$DEVICE" \
    --plain-frames --skip-existing || echo "[micro_10] WARNING floor motion render failed"
fi
if [ -n "$BLENDER_BIN" ]; then
  MATCH_ARG=()
  [ -f "$MATCH_JSON" ] && MATCH_ARG=(--match "$MATCH_JSON")
  "$BLENDER_BIN" -b --factory-startup --python-exit-code 1 \
    --python src/micro_render.py -- \
    --frames "$MOTION_SPEC" --out "$MOTION_DIR" \
    --res "$MOTION_RES" --samples "$MOTION_SAMPLES" --device "$DEVICE" \
    "${MATCH_ARG[@]}" || echo "[micro_10] WARNING our motion frame render failed"
fi
"$PY" src/join.py --moss "$FLOOR_MOTION" --rgba "$MOTION_DIR" \
  --opaque "$MOTION_DIR" --out "$MOTION_JOIN" --frames "${MOTION_FRAMES[@]}" \
  || echo "[micro_10] WARNING join.py motion failed"
for f in "${MOTION_FRAMES[@]}"; do
  ff="$(printf '%04d' "$f").png"; src="$MOTION_JOIN/$ff"
  [ -f "$src" ] && cp -f "$src" "$OUT/motion_$ff"
done
"$PY" - <<PY
import os, numpy as np
from PIL import Image
fr = list(range(836, 843)); vals = []; out="$OUT"
for a, b in zip(fr[:-1], fr[1:]):
    pa=os.path.join(out,f"motion_{a:04d}.png"); pb=os.path.join(out,f"motion_{b:04d}.png")
    if not (os.path.exists(pa) and os.path.exists(pb)):
        print(f"[micro_10] motion missing pair {a}->{b}"); continue
    ia=np.asarray(Image.open(pa).convert("RGB"),dtype=np.float64)
    ib=np.asarray(Image.open(pb).convert("RGB"),dtype=np.float64)
    d=float(np.abs(ia-ib).mean()); vals.append(d)
    print(f"[micro_10] motion {a}->{b} mean_abs_diff={d:.4f} (0-255)")
if vals:
    print(f"[micro_10] motion neighbours n={len(vals)} mean={np.mean(vals):.4f} median={np.median(vals):.4f} max={np.max(vals):.4f}")
PY
echo "== micro_10 done =="
