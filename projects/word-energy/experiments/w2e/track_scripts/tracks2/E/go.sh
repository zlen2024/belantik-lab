cd /c/Users/MuhamadDanielHakimiB/Desktop/master/projects/word-energy
for i in $(seq 1 14); do bash .tmp/tracks2/slot.sh C:/Users/MuhamadDanielHakimiB/Desktop/master/projects/word-energy/.tmp/tracks2/E/multi.py > .tmp/tracks2/E/last.log 2>&1; cat .tmp/tracks2/E/last.log >> .tmp/tracks2/E/multi.log; grep -q "LEFT 0" .tmp/tracks2/E/last.log && break; done
