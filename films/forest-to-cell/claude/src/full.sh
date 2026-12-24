#!/bin/bash
# bash src/full.sh NAME [SPP] [LANES...]: queues every missing frame of the film as lanes. A lane "ab" works through the far half, then helps with the near half; "a-" stops after the far half.
# Near-half workers need 16 GB of card memory each, far-half ones 11 GB, so at most five near ones run together.
D=/content/claude; cd $D; N=$1; S=${2:-256}; shift 2; L=${*:-ab ba ab ba a- ba}; rm -f hold_a hold_b; python3 src/runs.py full 1920 $S > jobs_$N.txt; for g in a b; do grep " $g\$" jobs_$N.txt > jobs_$N$g.txt; done
for l in $L; do echo "bash $D/src/lane.sh $N ${l:0:1} ${l:1:1}"; done > lanes_$N.txt
python3 /content/queue/q.py submit claude $N -w $(wc -l < lanes_$N.txt) -l lanes_$N.txt; sleep 2; python3 /content/queue/q.py status
