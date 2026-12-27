cd /c/Users/MuhamadDanielHakimiB/Desktop/master/projects/word-energy
W='C:/Users/MuhamadDanielHakimiB/Desktop/master/projects/word-energy/.tmp/tracks5/C'; S="bash .tmp/tracks5/slot.sh"; L=.tmp/tracks5/C
$S $W/pilot.py '{"arm":"reads","lr":-18,"K":0.0}' '{"arm":"hostavg","lr":0.5}' '{"arm":"hostavg","lr":0.5,"K":0.0}' '{"arm":"hostavg","lr":0.5,"seed":1}' '{"arm":"surr","lr":-18}' '{"arm":"surr","lr":-18,"seed":1}' > $L/pilot_ref.log 2>&1
for i in 1 2 3 4; do CHUNKS=4 $S $W/pilot.py '{"arm":"reads","lr":-18,"set":{"reads":4,"warm":512,"gap":64}}'; done > $L/pilot_704.log 2>&1
$S $W/start.py 1 > $L/start.log 2>&1
for i in 1 2 3 4 5 6 7 8; do CHUNKS=2 $S $W/pilot.py '{"arm":"reads","lr":-18}'; done > $L/pilot_full.log 2>&1
