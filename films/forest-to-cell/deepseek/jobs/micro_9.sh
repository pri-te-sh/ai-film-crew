#!/usr/bin/env bash
# Beat 5/6 pass 9: extended opaque cell sheet, frame crossfade 823->836,
# earlier wall contrast, calibration at 823/829/835, motion + timing checks.
# Pictures in renders/m9/.
set -uo pipefail
cd "$(dirname "$0")/.."

OUT="${OUT:-renders/m9}"
CAL_RES="${CAL_RES:-1280x720}"
CAL_SAMPLES="${CAL_SAMPLES:-96}"
BLEND_RES="${BLEND_RES:-960x540}"
BLEND_SAMPLES="${BLEND_SAMPLES:-96}"
MOTION_RES="${MOTION_RES:-640x360}"
MOTION_SAMPLES="${MOTION_SAMPLES:-64}"
TIME_RES="${TIME_RES:-1920x1080}"
TIME_SAMPLES="${TIME_SAMPLES:-128}"
DEVICE="${DEVICE:-OPTIX}"
MATCH_JSON="${MATCH_JSON:-work/micro_match.json}"
FADE_DIR="${FADE_DIR:-frames/micro_fade9}"
MOTION_DIR="${MOTION_DIR:-frames/micro_motion9}"
TIME_DIR="${TIME_DIR:-frames/micro_timing9}"
FLOOR_CAL="$OUT/_floor_cal"
FLOOR_BLEND="$OUT/_floor_blend"
FLOOR_MOTION="$OUT/_floor_motion"
JOIN_DIR="$OUT/_join_tmp"
MOTION_JOIN="$OUT/_motion_join"
BLENDER_BIN="${BLENDER:-}"

if [ -x ".venv/bin/python" ]; then PY=".venv/bin/python"; else PY="python3"; fi
mkdir -p "$OUT" "$FLOOR_CAL" "$FLOOR_BLEND" "$FLOOR_MOTION" "$JOIN_DIR" "$MOTION_JOIN" "$FADE_DIR" "$MOTION_DIR" "$TIME_DIR" work

F_A=823; F_B=829; F_C=835
FADE_START=835; FADE_END=894
BLEND_FRAMES=(820 823 826 829 832 835 838 842 846 850 856 862 870 880 894)
MOTION_FRAMES=(822 823 824 825 826 827 828 829 830 831 832 833 834 835 836 837 838)
echo "== micro_9: out=$OUT cal=${CAL_RES}/${CAL_SAMPLES} blend=${BLEND_RES}/${BLEND_SAMPLES} motion=${MOTION_RES}/${MOTION_SAMPLES} =="
echo "== calibration frames: A=$F_A B=$F_B C=$F_C; correction fade full<=$FADE_START -> 0 at $FADE_END =="
echo "== blend frames: ${BLEND_FRAMES[*]}; motion frames 822..838; timing frames 860,1000 at $TIME_RES =="

declare -A TAG_OF
TAG_OF[$F_A]="A"; TAG_OF[$F_B]="B"; TAG_OF[$F_C]="C"

# ---- calibration floor frames (floor renderer's own command, cached) ----
NEED_FLOOR=()
for f in "$F_A" "$F_B" "$F_C"; do
  tag="${TAG_OF[$f]}"
  [ -f "$OUT/leaf_${tag}_floor.png" ] || NEED_FLOOR+=("$f")
done
if [ "${#NEED_FLOOR[@]}" -gt 0 ]; then
  echo "== floor calibration frames ${NEED_FLOOR[*]} =="
  if [ -n "$BLENDER_BIN" ]; then
    "$BLENDER_BIN" -b --factory-startup --python-exit-code 1 \
      --python src/floor_render.py -- \
      --frames "${NEED_FLOOR[@]}" --out "$FLOOR_CAL" \
      --res "$CAL_RES" --samples "$CAL_SAMPLES" --device "$DEVICE" \
      --plain-frames --skip-existing || echo "[micro_9] WARNING floor calibration render failed"
  else
    echo "[micro_9] WARNING BLENDER not set; cannot render floor calibration"
  fi
fi
for f in "$F_A" "$F_B" "$F_C"; do
  tag="${TAG_OF[$f]}"; dst="$OUT/leaf_${tag}_floor.png"
  src="$FLOOR_CAL/$(printf '%04d' "$f").png"
  [ -f "$src" ] && cp -f "$src" "$dst"
  [ -f "$dst" ] || echo "[micro_9] WARNING missing floor calibration leaf_${tag}_floor.png"
done

# ---- calibration loop: our side only, max 4 clamped rounds ----
EV=0.0; GR=1.0; GG=1.0; GB=1.0; ROUNDS=0; CONVERGED=0
for round in 1 2 3 4; do
  ROUNDS=$round
  echo "== calibration round $round: exposure=$EV gain=($GR,$GG,$GB) =="
  if [ -z "$BLENDER_BIN" ]; then
    echo "ERROR: BLENDER not set: cannot render our calibration frames (bug)" >&2
    exit 3
  fi
  if ! "$BLENDER_BIN" -b --factory-startup --python-exit-code 1 \
      --python src/micro_render.py -- \
      --calib --calib-frames "$F_A,$F_B,$F_C" --out "$OUT" \
      --res "$CAL_RES" --samples "$CAL_SAMPLES" --device "$DEVICE" \
      --exposure "$EV" --gain "$GR" "$GG" "$GB" \
      --fade-start "$FADE_START" --fade-end "$FADE_END"; then
    echo "ERROR: our micro_render --calib failed in round $round (bug, not calibration)" >&2
    exit 3
  fi
  for tag in A B C; do
    p="$OUT/leaf_${tag}_micro.png"
    if [ ! -s "$p" ]; then
      echo "ERROR: our render gave no picture $p in round $round (bug)" >&2
      exit 3
    fi
  done

  CMP_OUT="$("$PY" src/micro_match.py --compare3 \
      "$OUT/leaf_A_micro.png" "$OUT/leaf_B_micro.png" "$OUT/leaf_C_micro.png" \
      "$OUT/leaf_A_floor.png" "$OUT/leaf_B_floor.png" "$OUT/leaf_C_floor.png" 2>&1)"
  CMP_RC=$?
  echo "$CMP_OUT"
  if [ "$CMP_RC" -eq 0 ]; then CONVERGED=1; break; fi
  if [ "$round" -eq 4 ]; then break; fi
  ADJ="$("$PY" src/micro_match.py --adjust3 \
      "$OUT/leaf_A_micro.png" "$OUT/leaf_B_micro.png" "$OUT/leaf_C_micro.png" \
      "$OUT/leaf_A_floor.png" "$OUT/leaf_B_floor.png" "$OUT/leaf_C_floor.png" \
      "$EV" "$GR" "$GG" "$GB" 1 2>/dev/null | head -n 1)"
  ARC=$?
  if [ "$ARC" -eq 0 ] && [ -n "$ADJ" ]; then
    read -r EV GR GG GB <<< "$ADJ"
    echo "== clamped next parameters: exposure=$EV gain=($GR,$GG,$GB) =="
  else
    echo "[micro_9] WARNING adjust failed; keeping previous parameters"
  fi
done
"$PY" - <<PY
import sys
sys.path.insert(0, "src")
import micro_match
micro_match.write_match_json(
    "$MATCH_JSON", float("$EV"), [float("$GR"), float("$GG"), float("$GB")],
    int("$FADE_START"), int("$FADE_END"),
    {"A": int("$F_A"), "B": int("$F_B"), "C": int("$F_C")},
    int("$ROUNDS"), bool(int("$CONVERGED")),
    note="extended opaque cell sheet; frame crossfade 823->836; wall contrast 832-852; spot 836-860 (30% weaker); green 846-878; chloroplasts 852-894")
PY

# ---- matching floor frames at 960x540 for 15 blends ----
NEED_FL=()
for f in "${BLEND_FRAMES[@]}"; do
  [ -f "$FLOOR_BLEND/$(printf '%04d' "$f").png" ] || NEED_FL+=("$f")
done
if [ "${#NEED_FL[@]}" -gt 0 ] && [ -n "$BLENDER_BIN" ]; then
  echo "== floor blend frames ${NEED_FL[*]} at ${BLEND_RES}/${BLEND_SAMPLES} =="
  "$BLENDER_BIN" -b --factory-startup --python-exit-code 1 \
    --python src/floor_render.py -- \
    --frames "${NEED_FL[@]}" --out "$FLOOR_BLEND" \
    --res "$BLEND_RES" --samples "$BLEND_SAMPLES" --device "$DEVICE" \
    --plain-frames --skip-existing || echo "[micro_9] WARNING floor blend render failed"
fi
for f in "${BLEND_FRAMES[@]}"; do
  src="$FLOOR_BLEND/$(printf '%04d' "$f").png"
  [ -f "$src" ] && cp -f "$src" "$OUT/floor_$(printf '%04d' "$f").png"
done
BLEND_SPEC="$(IFS=,; echo "${BLEND_FRAMES[*]}")"
if [ -n "$BLENDER_BIN" ]; then
  "$BLENDER_BIN" -b --factory-startup --python-exit-code 1 \
    --python src/micro_render.py -- \
    --frames "$BLEND_SPEC" --out "$FADE_DIR" \
    --res "$BLEND_RES" --samples "$BLEND_SAMPLES" --device "$DEVICE" \
    --match "$MATCH_JSON" || echo "[micro_9] WARNING our blend frames render failed"
fi
echo "== join.py blends (${BLEND_FRAMES[*]}) =="
"$PY" src/join.py --moss "$FLOOR_BLEND" --rgba "$FADE_DIR" \
  --opaque "$FADE_DIR" --out "$JOIN_DIR" --frames "${BLEND_FRAMES[@]}" \
  || echo "[micro_9] WARNING join.py blend failed; using our frames as fallback"
for f in "${BLEND_FRAMES[@]}"; do
  dst="$OUT/blend_$(printf '%04d' "$f").png"
  jsrc="$JOIN_DIR/$(printf '%04d' "$f").png"
  osrc="$FADE_DIR/$(printf '%04d' "$f").png"
  if [ -f "$jsrc" ]; then cp -f "$jsrc" "$dst"; echo "[micro_9] blend -> $dst"
  elif [ -f "$osrc" ]; then cp -f "$osrc" "$dst"; echo "[micro_9] blend fallback -> $dst"
  else echo "[micro_9] WARNING missing blend $f"; fi
done

# ---- motion check 822..838 blended at 640x360 ----
MOTION_SPEC="$(IFS=,; echo "${MOTION_FRAMES[*]}")"
NEED_MF=()
for f in "${MOTION_FRAMES[@]}"; do
  [ -f "$FLOOR_MOTION/$(printf '%04d' "$f").png" ] || NEED_MF+=("$f")
done
if [ "${#NEED_MF[@]}" -gt 0 ] && [ -n "$BLENDER_BIN" ]; then
  echo "== floor motion frames ${NEED_MF[*]} at ${MOTION_RES}/${MOTION_SAMPLES} =="
  "$BLENDER_BIN" -b --factory-startup --python-exit-code 1 \
    --python src/floor_render.py -- \
    --frames "${NEED_MF[@]}" --out "$FLOOR_MOTION" \
    --res "$MOTION_RES" --samples "$MOTION_SAMPLES" --device "$DEVICE" \
    --plain-frames --skip-existing || echo "[micro_9] WARNING floor motion render failed"
fi
if [ -n "$BLENDER_BIN" ]; then
  "$BLENDER_BIN" -b --factory-startup --python-exit-code 1 \
    --python src/micro_render.py -- \
    --frames "$MOTION_SPEC" --out "$MOTION_DIR" \
    --res "$MOTION_RES" --samples "$MOTION_SAMPLES" --device "$DEVICE" \
    --match "$MATCH_JSON" || echo "[micro_9] WARNING our motion frames render failed"
fi
"$PY" src/join.py --moss "$FLOOR_MOTION" --rgba "$MOTION_DIR" \
  --opaque "$MOTION_DIR" --out "$MOTION_JOIN" --frames "${MOTION_FRAMES[@]}" \
  || echo "[micro_9] WARNING join.py motion failed"
for f in "${MOTION_FRAMES[@]}"; do
  src="$MOTION_JOIN/$(printf '%04d' "$f").png"
  [ -f "$src" ] && cp -f "$src" "$OUT/motion_$(printf '%04d' "$f").png"
done
"$PY" - <<PY
import os, numpy as np
from PIL import Image
fr = list(range(822, 839))
out = "$OUT"
vals = []
for a, b in zip(fr[:-1], fr[1:]):
    pa = os.path.join(out, f"motion_{a:04d}.png")
    pb = os.path.join(out, f"motion_{b:04d}.png")
    if not (os.path.exists(pa) and os.path.exists(pb)):
        print(f"[micro_9] motion missing pair {a}->{b}")
        continue
    ia = np.asarray(Image.open(pa).convert("RGB"), dtype=np.float64)
    ib = np.asarray(Image.open(pb).convert("RGB"), dtype=np.float64)
    d = float(np.abs(ia - ib).mean())
    vals.append(d)
    print(f"[micro_9] motion {a}->{b} mean_abs_diff={d:.4f} (0-255)")
if vals:
    print(f"[micro_9] motion neighbours n={len(vals)} mean={np.mean(vals):.4f} median={np.median(vals):.4f} max={np.max(vals):.4f}")
else:
    print("[micro_9] motion no pairs measured")
PY

# ---- timing two 1920x1080 film frames 860 and 1000 ----
rm -f "$TIME_DIR/0860.png" "$TIME_DIR/1000.png"
TIMING_LOG="$OUT/timing_1920x1080.log"
if [ -n "$BLENDER_BIN" ]; then
  "$BLENDER_BIN" -b --factory-startup --python-exit-code 1 \
    --python src/micro_render.py -- \
    --frames "860,1000" --out "$TIME_DIR" \
    --res "$TIME_RES" --samples "$TIME_SAMPLES" --device "$DEVICE" \
    --match "$MATCH_JSON" >"$TIMING_LOG" 2>&1 \
    || echo "[micro_9] WARNING timing render failed"
  grep -E "FRAME f=(860|1000)" "$TIMING_LOG" || echo "[micro_9] WARNING no FRAME timing lines"
else
  echo "[micro_9] WARNING BLENDER not set; no 1920x1080 timing"
fi
echo "== micro_9 done =="
