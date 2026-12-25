#!/usr/bin/env bash
# Beat 5/6 pass 7: moss -> leaf colour match calibration.
# Renders 3 frames (nearest 4.5 mm, nearest 2.2 mm, middle) from BOTH scenes
# into renders/m7/leaf_A_micro.png / leaf_A_floor.png (etc), prints
# P5/P50/P95 and mean RGB of the middle third of each pair + difference,
# adjusts ONLY our side (one exposure EV + one RGB colour gain, clamped,
# max 4 rounds) with a smooth fade to nothing by the frame where the leaf
# surface is fully passed (cell-view entry, distance <= 200 um), saves
# work/micro_match.json, and renders 8 fade frames 5 apart through the fade
# with join.py into renders/m7/blend_NNNN.png.
# Local checks can use fake numbers; never stops on calibration error.
set -uo pipefail
cd "$(dirname "$0")/.."

OUT="${OUT:-renders/m7}"
RES="${RES:-1280x720}"
SAMPLES="${SAMPLES:-96}"
DEVICE="${DEVICE:-OPTIX}"
MOSS_DIR="${MOSS_DIR:-frames/moss}"
FADE_FRAMES_DIR="${FADE_FRAMES_DIR:-frames/micro_fade7}"
JOIN_TMP="${JOIN_TMP:-renders/m7/_join_tmp}"
FLOOR_RAW="${FLOOR_RAW:-renders/m7/_floor_raw}"
BLEND_RES="${BLEND_RES:-960x540}"
BLEND_SAMPLES="${BLEND_SAMPLES:-96}"
MATCH_JSON="${MATCH_JSON:-work/micro_match.json}"
BLENDER_BIN="${BLENDER:-}"

if [ -x ".venv/bin/python" ]; then PY=".venv/bin/python"; else PY="python3"; fi
mkdir -p "$OUT" "$FLOOR_RAW" "$FADE_FRAMES_DIR" "$JOIN_TMP" work

# frame numbers and fade from path.py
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
span = (8 - 1) * 5
bs = fs + max(0, (fe - fs - span) // 2)
bf = [bs + 5 * k for k in range(8)]
print(f"{fA} {fB} {fC} {fs} {fe} {' '.join(str(x) for x in bf)}")
PY
)"
read -r -a BLEND_FRAMES <<< "$BLEND_FRAMES_STR"
echo "== micro_7: frames A=$F_A B=$F_B C=$F_C; fade $FADE_START..$FADE_END; blend frames: ${BLEND_FRAMES[*]} =="
"$PY" - <<PY
import sys
sys.path.insert(0, "src")
import path, join
for tag, f in (("A", $F_A), ("B", $F_B), ("C", $F_C)):
    st = path.state(f)
    dmm = st.distance * 1e3
    print(f"== calibration frame {tag}: frame={f} distance={dmm:.3f}mm join_weight={join.weight_cell(dmm):.3f}")
print(f"== correction fade: full before frame {$FADE_START}, smooth to 0 at frame {$FADE_END} (cell-view entry / leaf surface fully passed; {int($FADE_END) - int($FADE_START)} frames)")
PY

# ---- floor scene frames (floor renderer's own command, cached) ----
declare -a NEED_FLOOR
declare -A TAG_OF
TAG_OF[$F_A]="A"; TAG_OF[$F_B]="B"; TAG_OF[$F_C]="C"
for f in "$F_A" "$F_B" "$F_C"; do
  tag="${TAG_OF[$f]}"
  dst="$OUT/leaf_${tag}_floor.png"
  if [ ! -f "$dst" ]; then NEED_FLOOR+=("$f"); fi
done
if [ "${#NEED_FLOOR[@]}" -gt 0 ]; then
  echo "== floor renderer: frames ${NEED_FLOOR[*]} -> $FLOOR_RAW =="
  if [ -n "$BLENDER_BIN" ]; then
    "$BLENDER_BIN" -b --factory-startup --python-exit-code 1 \
      --python src/floor_render.py -- \
      --frames "${NEED_FLOOR[@]}" --out "$FLOOR_RAW" \
      --res "$RES" --samples "$SAMPLES" --device "$DEVICE" \
      --plain-frames --skip-existing || echo "[micro_7] WARNING floor render failed; continuing"
  else
    echo "[micro_7] WARNING BLENDER not set; cannot render floor frames"
  fi
fi
for f in "$F_A" "$F_B" "$F_C"; do
  tag="${TAG_OF[$f]}"
  dst="$OUT/leaf_${tag}_floor.png"
  src="$FLOOR_RAW/$(printf '%04d' "$f").png"
  if [ -f "$src" ]; then cp -f "$src" "$dst"; fi
  if [ ! -f "$dst" ]; then echo "[micro_7] WARNING missing floor picture leaf_${tag}_floor.png"; fi
done

# ---- calibration loop: our side only, max 4 rounds, clamped ----
EV=0.0; GR=1.0; GG=1.0; GB=1.0
ROUNDS=0; CONVERGED=0
for round in 1 2 3 4; do
  ROUNDS=$round
  echo "== calibration round $round: exposure=$EV gain=($GR,$GG,$GB) =="
  if [ -n "$BLENDER_BIN" ]; then
    "$BLENDER_BIN" -b --factory-startup --python-exit-code 1 \
      --python src/micro_render.py -- \
      --calib --out "$OUT" --res "$RES" --samples "$SAMPLES" --device "$DEVICE" \
      --exposure "$EV" --gain "$GR" "$GG" "$GB" \
      --fade-start "$FADE_START" --fade-end "$FADE_END" \
      || echo "[micro_7] WARNING micro calib render failed round $round; continuing"
  else
    echo "[micro_7] WARNING BLENDER not set; using existing micro pictures"
  fi

  # print middle-third stats and difference for A/B/C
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
    echo "[micro_7] WARNING adjust failed; keeping previous parameters"
  fi
done

# ensure the three micro pictures exist even after an error
for tag in A B C; do
  if [ ! -f "$OUT/leaf_${tag}_micro.png" ] && [ -n "$BLENDER_BIN" ]; then
    "$BLENDER_BIN" -b --factory-startup --python-exit-code 1 \
      --python src/micro_render.py -- --calib --out "$OUT" \
      --res "$RES" --samples "$SAMPLES" --device "$DEVICE" \
      --exposure "$EV" --gain "$GR" "$GG" "$GB" \
      --fade-start "$FADE_START" --fade-end "$FADE_END" \
      || echo "[micro_7] WARNING fallback calib render failed"
    break
  fi
done

# save work/micro_match.json (always, even if not converged)
# attach calibration frame numbers into the JSON too
"$PY" - <<PY
import sys
sys.path.insert(0, "src")
import micro_match
micro_match.write_match_json(
    "$MATCH_JSON", float("$EV"), [float("$GR"), float("$GG"), float("$GB")],
    int("$FADE_START"), int("$FADE_END"),
    {"A": int("$F_A"), "B": int("$F_B"), "C": int("$F_C")},
    int("$ROUNDS"), bool(int("$CONVERGED")),
    note="adjusted our side only; exposure+RGB gain fade via smoothstep to none by cell-view entry")
PY

# ---- 8 fade frames 5 apart, join.py -> renders/m7/blend_NNNN.png ----
FADE_SPEC="$(IFS=,; echo "${BLEND_FRAMES[*]}")"
echo "== fade blend frames: ${BLEND_FRAMES[*]} =="
if [ -n "$BLENDER_BIN" ]; then
  "$BLENDER_BIN" -b --factory-startup --python-exit-code 1 \
    --python src/micro_render.py -- \
    --frames "$FADE_SPEC" --out "$FADE_FRAMES_DIR" \
    --res "$BLEND_RES" --samples "$BLEND_SAMPLES" --device "$DEVICE" \
    --match "$MATCH_JSON" \
    || echo "[micro_7] WARNING fade frame render failed; continuing"
fi
"$PY" src/join.py --moss "$MOSS_DIR" --rgba "$FADE_FRAMES_DIR" \
  --opaque "$FADE_FRAMES_DIR" --out "$JOIN_TMP" --frames "${BLEND_FRAMES[@]}" \
  || echo "[micro_7] WARNING join.py failed; using our frames as fallback"
for f in "${BLEND_FRAMES[@]}"; do
  dst="$OUT/blend_$(printf '%04d' "$f").png"
  jsrc="$JOIN_TMP/$(printf '%04d' "$f").png"
  osrc="$FADE_FRAMES_DIR/$(printf '%04d' "$f").png"
  if [ -f "$jsrc" ]; then cp -f "$jsrc" "$dst"; echo "[micro_7] blend -> $dst"
  elif [ -f "$osrc" ]; then cp -f "$osrc" "$dst"; echo "[micro_7] blend fallback -> $dst"
  else echo "[micro_7] WARNING missing blend for frame $f"; fi
done
echo "== micro_7 done =="
