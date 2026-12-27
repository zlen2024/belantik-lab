#!/bin/bash
# loop.sh jobs.json : reruns drec.py until nothing is left
R=C:/Users/MuhamadDanielHakimiB/Desktop/master/projects/word-energy/.tmp/tracks5
for i in 1 2 3 4 5 6 7 8 9; do o=$(bash $R/slot.sh "$R/D/drec.py" "$R/D/$1" 2>&1); echo "$o" | grep -v Warn; echo "$o" | grep -q "not run\|Terminated" || break; done
