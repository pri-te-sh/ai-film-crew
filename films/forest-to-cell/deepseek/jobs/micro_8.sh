#!/usr/bin/env bash
# Beat 5/6 pass 8: staged moss->glowing look + colour match against floor.
# Pictures in renders/m8/:
#   leaf_A/B/C_micro.png + leaf_A/B/C_floor.png (calibration at 1280x720)
#   blend_NNNN.png for frames 798,802,806,810,814,818,821,830,840,850,865,880,894
#   floor_NNNN.png matching floor frames at 960x540 (and join.py input dir).
# Calibration: max 4 rounds, our side only, exposure EV + RGB gain,
# smoothstep fade full through frame 821 to 0 at frame 894 (cell entry).
# If our own round-1 render fails or gives no picture -> hard error (bug).
set -uo pipefail
cd "$(dirname "$0")/.."

OUT="${OUT:-renders/m8}"
CAL_RES="${CAL_RES:-1280x720}"
CAL_SAMPLES="${CAL_SAMPLES:-96}"
BLEND_RES="${BLEND_RES:-960x540}"
BLEND_SAMPLES="${BLEND_SAMPLES:-96}"
DEVICE="${DEVICE:-OPTIX}"
MATCH_JSON="${MATCH_JSON:-work/micro_match.json}"
FADE_DIR="${FADE_DIR:-frames/micro_fade8}"
FLOOR_CAL="$OUT/_floor_cal"
FLOOR_BLEND="$OUT/_floor_blend"
JOIN_DIR="$OUT/_join_tmp"
BLENDER_BIN="${BLENDER:-}"

if [ -x ".venv/bin/python" ]; then PY=".venv/bin/python"; else PY="python3"; fi
mkdir -p "$OUT" "$FLOOR_CAL" "$FLOOR_BLEND" "$FADE_DIR" "$JOIN_DIR" work

# paths/frames/fade from path.py
read -r F_A F_B F_C FADE_START FADE_END BLEND_FRAMES_STR <<< "$("$PY" - <<'PY'
import sys
sys.path.insert(0, "src")
import path
fA = int(round(path.frame_for_distance(0.0045)))
fB = int(round(path.frame_for_distance(0.0022)))
fC = int(round((fA + fB) / 2.0))
def first_le(d):
    f0 = max(1, int(path.frame_for_distance(d)) - 3)
    for f in range(f0, f0 + 12):
        if path.state(f).distance <= d + 1e-12:
            return f
    return int(round(path.frame_for_distance(d)))
fs = first_le(0.0022)
fe = first_le(0.0002)
if fe - fs < 40:
    fs = fe - 40
bf = [798, 802, 806, 810, 814, 818, 821, 830, 840, 850, 865, 880, 894]
print(f"{fA} {fB} {fC} {fs} {fe} {' '.join(str(x) for x in bf)}")
PY
)"
read -r -a BLEND_FRAMES <<< "$BLEND_FRAMES_STR"
echo "== micro_8: out=$OUT cal=${CAL_RES}/${CAL_SAMPLES} blend=${BLEND_RES}/${BLEND_SAMPLES} =="
echo "== calibration frames: A=$F_A B=$F_B C=$F_C; fade full<=$FADE_START -> 0 at $FADE_END =="
echo "== blended frames (inside crossfade/fade): ${BLEND_FRAMES[*]} =="

# ---- calibration floor frames (floor renderer's own command, cached) ----
declare -A TAG_OF
TAG_OF[$F_A]="A"; TAG_OF[$F_B]="B"; TAG_OF[$F_C]="C"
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
      --plain-frames --skip-existing || echo "[micro_8] WARNING floor calibration render failed"
  else
    echo "[micro_8] WARNING BLENDER not set; cannot render floor calibration"
  fi
fi
for f in "$F_A" "$F_B" "$F_C"; do
  tag="${TAG_OF[$f]}"
  dst="$OUT/leaf_${tag}_floor.png"
  src="$FLOOR_CAL/$(printf '%04d' "$f").png"
  [ -f "$src" ] && cp -f "$src" "$dst"
  [ -f "$dst" ] || echo "[micro_8] WARNING missing floor calibration leaf_${tag}_floor.png"
done

# ---- calibration loop: our side only, max 4 rounds, clamped ----
EV=0.0; GR=1.0; GG=1.0; GB=1.0
ROUNDS=0; CONVERGED=0
for round in 1 2 3 4; do
  ROUNDS=$round
  echo "== calibration round $round: exposure=$EV gain=($GR,$GG,$GB) =="
  if [ -z "$BLENDER_BIN" ]; then
    echo "ERROR: BLENDER not set: cannot render our calibration frames (bug)" >&2
    exit 3
  fi
  if ! "$BLENDER_BIN" -b --factory-startup --python-exit-code 1 \
      --python src/micro_render.py -- \
      --calib --out "$OUT" --res "$CAL_RES" --samples "$CAL_SAMPLES" \
      --device "$DEVICE" --exposure "$EV" --gain "$GR" "$GG" "$GB" \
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
    echo "[micro_8] WARNING adjust failed; keeping previous parameters"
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
    note="staged moss->glow look; our exposure+RGB gain fade smoothstep to none at cell entry")
PY

# ---- matching floor frames at 960x540 for join.py ----
BLEND_LIST=("${BLEND_FRAMES[@]}")
NEED_FL=()
for f in "${BLEND_LIST[@]}"; do
  [ -f "$FLOOR_BLEND/$(printf '%04d' "$f").png" ] || NEED_FL+=("$f")
done
if [ "${#NEED_FL[@]}" -gt 0 ] && [ -n "$BLENDER_BIN" ]; then
  echo "== floor blend frames ${NEED_FL[*]} at ${BLEND_RES}/${BLEND_SAMPLES} =="
  "$BLENDER_BIN" -b --factory-startup --python-exit-code 1 \
    --python src/floor_render.py -- \
    --frames "${NEED_FL[@]}" --out "$FLOOR_BLEND" \
    --res "$BLEND_RES" --samples "$BLEND_SAMPLES" --device "$DEVICE" \
    --plain-frames --skip-existing || echo "[micro_8] WARNING floor blend render failed"
fi
for f in "${BLEND_LIST[@]}"; do
  src="$FLOOR_BLEND/$(printf '%04d' "$f").png"
  [ -f "$src" ] && cp -f "$src" "$OUT/floor_$(printf '%04d' "$f").png"
done

# ---- our frames at 960x540 with saved match JSON, then join.py ----
FADE_SPEC="$(IFS=,; echo "${BLEND_LIST[*]}")"
if [ -n "$BLENDER_BIN" ]; then
  "$BLENDER_BIN" -b --factory-startup --python-exit-code 1 \
    --python src/micro_render.py -- \
    --frames "$FADE_SPEC" --out "$FADE_DIR" \
    --res "$BLEND_RES" --samples "$BLEND_SAMPLES" --device "$DEVICE" \
    --match "$MATCH_JSON" || echo "[micro_8] WARNING our fade frame render failed"
fi
echo "== join.py with matching floor frames (${BLEND_LIST[*]}) =="
"$PY" src/join.py --moss "$FLOOR_BLEND" --rgba "$FADE_DIR" \
  --opaque "$FADE_DIR" --out "$JOIN_DIR" --frames "${BLEND_LIST[@]}" \
  || echo "[micro_8] WARNING join.py failed; using our frames as fallback"
for f in "${BLEND_LIST[@]}"; do
  dst="$OUT/blend_$(printf '%04d' "$f").png"
  jsrc="$JOIN_DIR/$(printf '%04d' "$f").png"
  osrc="$FADE_DIR/$(printf '%04d' "$f").png"
  if [ -f "$jsrc" ]; then cp -f "$jsrc" "$dst"; echo "[micro_8] blend -> $dst"
  elif [ -f "$osrc" ]; then cp -f "$osrc" "$dst"; echo "[micro_8] blend fallback -> $dst"
  else echo "[micro_8] WARNING missing blend for frame $f"; fi
done
echo "== micro_8 done =="
