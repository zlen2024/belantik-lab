T="C:/Users/MuhamadDanielHakimiB/Desktop/master/projects/word-energy/.tmp/tracks3/A/t.py"
for m in noise hard soft; do bash .tmp/tracks3/slot.sh $T $m w2v 1.25 .1 0 1638400; bash .tmp/tracks3/slot.sh $T $m own 1.25 .28 0 1638400; done
