#!/bin/bash
# q.sh log script args... : one job through the shared queue
W=C:/Users/MuhamadDanielHakimiB/Desktop/master/projects/word-energy/.tmp/tracks2/C; L=$1; s=$2; shift 2
cd /c/Users/MuhamadDanielHakimiB/Desktop/master/projects/word-energy; bash .tmp/tracks2/slot.sh "$W/$s" "$@" </dev/null >.tmp/tracks2/C/$L.log 2>&1; echo "exit $?" >>.tmp/tracks2/C/$L.log
