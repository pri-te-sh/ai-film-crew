#!/bin/bash
# bash run_job.sh JOB : unpack fz.zip over /content/fz, run jobs/JOB.sh, zip what it rendered
cd /content; mkdir -p fz; [ -f fz.zip ] && python3 -m zipfile -e fz.zip fz; cd fz; mkdir -p logs; export BLENDER=/content/blender/blender; touch /tmp/t0; T0=$SECONDS
bash jobs/$1.sh > logs/$1.log 2>&1; echo "job $1 exit $? in $((SECONDS-T0)) s"
grep -aE 'Traceback|Error|error:|out of memory|Saved:|\[render\]' logs/$1.log | grep -av 'DeprecationWarning' | tail -40
find renders logs -newer /tmp/t0 -type f | sort > /tmp/new.txt; wc -l < /tmp/new.txt; python3 - "$1" <<'P'
import sys,zipfile
z=zipfile.ZipFile(f'/content/out_{sys.argv[1]}.zip','w')
for l in open('/tmp/new.txt'): z.write(l.strip())
z.close()
P
sha256sum /content/out_$1.zip
