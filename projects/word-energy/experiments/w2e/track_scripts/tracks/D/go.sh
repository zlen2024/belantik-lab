#!/bin/bash
# go.sh cfg out : repeat slot runs until all configs are done
W='C:/Users/MuhamadDanielHakimiB/Desktop/master/projects/word-energy/.tmp/tracks/D'
while :; do o=$(bash /c/Users/MuhamadDanielHakimiB/Desktop/master/projects/word-energy/.tmp/tracks/slot.sh "$W/opt.py" "$W/$1" "$W/$2" 2>&1); echo "$o" | tail -45; echo "$o" | grep -q '^TIME' || break; done
