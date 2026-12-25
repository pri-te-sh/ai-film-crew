#!/usr/bin/env bash
# Pass 10: fix frame-813+ lens, move wrong old-lens film frames, render
# missing 813..A+14 with 3 parallel shards, join 806..A+16 with frames/micro,
# motion copies + neighbour warnings, and 960x540 stills.
set -euo pipefail
cd "$(dirname "$0")/.."

FLOOR_DIR="${FLOOR_DIR:-frames/floor}"
OLD_DIR="${OLD_DIR:-frames/floor_oldlens}"
MICRO_DIR="${MICRO_DIR:-frames/micro}"
JOIN_OUT="${JOIN_OUT:-frames/join_test}"
MOVE_OUT="${MOVE_OUT:-frames/l10move}"
RENDERS_OUT="${RENDERS_OUT:-renders/l10}"
RENDER_SHARDS="${RENDER_SHARDS:-3}"
WAIT_SECONDS="${WAIT_SECONDS:-1200}"
BLENDER_BIN="${BLENDER:?BLENDER environment variable is not set}"
if [ -x ".venv/bin/python" ]; then PY=".venv/bin/python"; else PY="python3"; fi

A="$("$PY" -c "import sys; sys.path.insert(0,'src'); import join; print(join.join_A())" 2>/dev/null || echo 842)"
LAST_RENDER=$(( A + 14 ))
JOIN_END=$(( A + 16 ))
echo "== moss_10 A=$A last_render=$LAST_RENDER join_end=$JOIN_END =="

echo "== moss_10 (a) move wrong film frames 813..846 -> $OLD_DIR =="
mkdir -p "$OLD_DIR"
moved=0
for f in $(seq 813 846); do
  nm=$(printf "%04d.png" "$f")
  src="$FLOOR_DIR/$nm"
  if [ -f "$src" ]; then
    mv -f "$src" "$OLD_DIR/$nm"
    moved=$(( moved + 1 ))
  else
    echo "MOVE skip $src (does not exist)"
  fi
done
echo "MOVE done: moved=$moved -> $OLD_DIR (not deleted)"

echo "== moss_10 (b) render missing 813..$LAST_RENDER, $RENDER_SHARDS shards =="
OUT="$FLOOR_DIR" PARALLEL="$RENDER_SHARDS" BLENDER="$BLENDER_BIN" bash jobs/floor_final.sh

echo "== moss_10 (c) wait for micro frames 806..$JOIN_END (up to ${WAIT_SECONDS}s) =="
waited=0
while :; do
  missing=()
  for f in $(seq 816 "$JOIN_END"); do
    [ -f "$MICRO_DIR/$(printf "%04d.png" "$f")" ] || missing+=("$f")
  done
  if [ "${#missing[@]}" -eq 0 ]; then
    echo "MICRO frames ready (806..$JOIN_END)"
    break
  fi
  if [ "$waited" -ge "$WAIT_SECONDS" ]; then
    echo "WARN: timeout waiting for ${#missing[@]} micro frames (first ${missing[0]}); joining available"
    break
  fi
  echo "waiting for ${#missing[@]} micro frames (first ${missing[0]})..."
  sleep 10
  waited=$(( waited + 10 ))
done
mkdir -p "$JOIN_OUT"
all_ready=1
for f in $(seq 816 "$JOIN_END"); do
  [ -f "$MICRO_DIR/$(printf "%04d.png" "$f")" ] || { all_ready=0; break; }
done
if [ "$all_ready" -eq 1 ]; then
  "$PY" src/join.py --moss "$FLOOR_DIR" --rgba "$MICRO_DIR" \
    --opaque "$MICRO_DIR" --out "$JOIN_OUT" --start 816 --end "$JOIN_END"
else
  join_frames=()
  for f in $(seq 816 "$JOIN_END"); do
    nm=$(printf "%04d.png" "$f")
    [ -f "$MICRO_DIR/$nm" ] && [ -f "$FLOOR_DIR/$nm" ] && join_frames+=("$f")
  done
  if [ "${#join_frames[@]}" -gt 0 ]; then
    "$PY" src/join.py --moss "$FLOOR_DIR" --rgba "$MICRO_DIR" \
      --opaque "$MICRO_DIR" --out "$JOIN_OUT" --frames "${join_frames[@]}"
  else
    echo "ERROR: no floor+micro frames available to join" >&2
    exit 5
  fi
fi

for f in $(seq 806 815); do cp -f "$FLOOR_DIR/$(printf "%04d.png" "$f")" "$JOIN_OUT/"; done
echo "== moss_10 (d) 640x360 copies -> $MOVE_OUT + neighbour warnings =="
mkdir -p "$MOVE_OUT"
"$PY" - "$JOIN_OUT" "$MOVE_OUT" 806 "$JOIN_END" <<'PY'
import os
import sys
import numpy as np
from PIL import Image

join_out, move_out, f0, f1 = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
frames = []
for f in range(f0, f1 + 1):
    p = os.path.join(join_out, "%04d.png" % f)
    if not os.path.exists(p):
        continue
    im = Image.open(p).convert("RGB")
    im.resize((640, 360), Image.Resampling.LANCZOS).save(
        os.path.join(move_out, "%04d.png" % f))
    frames.append(f)
arrs = {}
for f in frames:
    arrs[f] = np.asarray(Image.open(os.path.join(move_out, "%04d.png" % f)).convert("RGB"),
                          dtype=np.float64)
diffs = []
for a, b in zip(frames[:-1], frames[1:]):
    if b != a + 1:
        continue
    d = float(np.abs(arrs[b] - arrs[a]).mean())
    diffs.append((a, b, d))
print("MOVE copies=%d -> %s; pairs=%d" % (len(frames), move_out, len(diffs)))
vals = [p[2] for p in diffs]
for i, (a, b, d) in enumerate(diffs):
    nbr = []
    for j in range(max(0, i - 3), min(len(diffs), i + 4)):
        if j != i:
            nbr.append(diffs[j][2])
    nbr = nbr[:6]
    med = float(np.median(nbr)) if nbr else 0.0
    warn = med > 0.0 and d > 1.4 * med
    print("DIFF %d-%d %.3f (neighbour median %.3f%s)"
          % (a, b, d, med, " WARNING >1.4x" if warn else ""))
if diffs:
    vals = np.asarray(vals)
    print("DIFF median=%.3f max=%.3f (%.3f at %d-%d)"
          % (float(np.median(vals)), float(vals.max()),
             diffs[int(vals.argmax())][2], diffs[int(vals.argmax())][0],
             diffs[int(vals.argmax())][1]))
PY

echo "== moss_10 (e) 960x540 pictures -> $RENDERS_OUT =="
mkdir -p "$RENDERS_OUT"
"$PY" - "$JOIN_OUT" "$RENDERS_OUT" "$A" <<'PY'
import os
import sys
from PIL import Image

join_out, out_dir, A = sys.argv[1], sys.argv[2], int(sys.argv[3])
pics = [806, 812, 816, 820, 826, 832, 838, A, A + 3, A + 6, A + 9,
        A + 12, A + 16]
seen = set()
for f in pics:
    if f in seen:
        continue
    seen.add(f)
    src = os.path.join(join_out, "%04d.png" % f)
    if not os.path.exists(src):
        print("WARN missing joined frame %04d for picture" % f)
        continue
    im = Image.open(src).convert("RGB").resize((960, 540),
                                               Image.Resampling.LANCZOS)
    dst = os.path.join(out_dir, "join_%04d.png" % f)
    im.save(dst)
    print("PIC %04d -> %s" % (f, dst))
PY
echo "== moss_10 done =="
