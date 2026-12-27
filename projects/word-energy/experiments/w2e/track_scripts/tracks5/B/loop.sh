#!/bin/bash
# bash loop.sh jobs.txt : one JSON per line; repeats each job through slot.sh until it is finished
R=/c/Users/MuhamadDanielHakimiB/Desktop/master/projects/word-energy; cd $R
while read -r j; do [ -z "$j" ] && continue
 for t in 1 2 3 4 5; do o=$(bash .tmp/tracks5/slot.sh C:/Users/MuhamadDanielHakimiB/Desktop/master/projects/word-energy/.tmp/tracks5/B/sc.py "$j" 2>&1 </dev/null); echo "$o" | tail -4; echo "$o" | grep -q -E "mean|have" && break; done
done < $1
