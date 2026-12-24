#!/bin/bash
# bash src/lane.sh NAME FIRST THEN: one render lane. Takes the open runs of group FIRST one after another, then those of group THEN ("-" = none). A lane never takes a run another lane has.
D=/content/claude; cd $D; mkdir -p claims_$1; bad=0
for g in $2 $3; do [ $g = - ] && continue
  while read -r l; do k=$(echo "$l" | md5sum | cut -c1-12); mkdir claims_$1/$k 2>/dev/null || continue; $l < /dev/null || bad=1; done < jobs_$1$g.txt
done; exit $bad
