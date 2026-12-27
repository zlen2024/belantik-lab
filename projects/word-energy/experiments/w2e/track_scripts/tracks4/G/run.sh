#!/bin/bash
# run.sh logname script args
cd /c/Users/MuhamadDanielHakimiB/Desktop/master/projects/word-energy; G=.tmp/tracks4/G; l=$1; n=$2; shift 2
PYTHONUNBUFFERED=1 bash .tmp/tracks4/slot.sh "C:/Users/MuhamadDanielHakimiB/Desktop/master/projects/word-energy/$G/$n.py" "$@" > $G/$l.log 2>&1; echo "exit $?" >> $G/$l.log
