#!/bin/bash
# bash src/film.sh pack OUT NAME [CRF]: checks that all frames are there and makes the mp4
D=$(cd "$(dirname "$0")/.." && pwd); cd "$D";
case $1 in
pack) cd $2; python3 - <<'P'
import glob, os
f = sorted(glob.glob('????.png')); miss = [i for i in range(960) if f'{i:04d}.png' not in f]; print(len(f), 'frames, missing', miss[:20], 'smallest', min(os.path.getsize(x) for x in f), 'MB', round(sum(os.path.getsize(x) for x in f) / 1e6))
P
ffmpeg -loglevel error -y -framerate 24 -i %04d.png -c:v libx264 -preset slow -crf ${4:-14} -pix_fmt yuv420p -color_primaries bt709 -color_trc bt709 -colorspace bt709 -vf scale=out_color_matrix=bt709 $D/$3.mp4; ls -la $D/$3.mp4; sha256sum $D/$3.mp4;;
esac
