#!/bin/bash
# One render slot: bash src/job.sh OUT WIDTH SPP FRAMES [GROUP]     FRAMES = 12 | 3,8,40 | 0-119 | 0-369:8
# Runs in the foreground until its frames are done. Finished frames are skipped, so a lost worker only costs the frame it was on; it tries again by itself up to 4 times.
# A file hold_GROUP in the project folder makes the jobs of that group leave their slots after the frame they are on.
# All frames of one job must lie on one side of the scale switch (below SW, or SW and above).
D=$(cd "$(dirname "$0")/.." && pwd); cd "$D"; BL=${BLENDER:?needs the BLENDER of the shared queue}; export GROUP=${5:--}; mkdir -p logs "$1"; L=logs/job_$(echo "$1_$4" | tr -c 'A-Za-z0-9\n' _ | cut -c1-60).log; : > "$L"
for try in 1 2 3 4; do
  [ -e "hold_$GROUP" ] && { echo "$(date +%T) $4 held"; exit 0; }
  "$BL" -b --factory-startup --python-exit-code 1 --python "$D/src/render.py" -- --device OPTIX --out "$1" --w "$2" --spp "$3" --frames "$4" >> "$L" 2>&1; x=$?
  echo "$(date +%T) job $1 $(echo $4 | cut -c1-20) try $try exit $x, $(grep -c ^FRAME "$L") frames"; [ $x = 0 ] && exit 0
  grep -E 'Error|error:|line |Failed' "$L" | tail -5; sleep 20
done; exit $x
