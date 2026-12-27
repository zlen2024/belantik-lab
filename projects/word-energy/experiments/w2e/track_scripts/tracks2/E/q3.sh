cd /c/Users/MuhamadDanielHakimiB/Desktop/master/projects/word-energy
B=C:/Users/MuhamadDanielHakimiB/Desktop/master/projects/word-energy/.tmp/tracks2/E
r(){ bash .tmp/tracks2/slot.sh $B/sur.py "$@"; }
C="C_128-64-slot64+128:128,64,-.0026,.88,2.92"
c="C_128-64-slot64+128:128,64,-.0004,.723,2.64"
bash .tmp/tracks2/slot.sh $B/val.py 24 .28 800 0 real surr exact
r 24 1200000 .2 "$C" exact w2v
r 48 600000 .28 "$c" "cur:1024,512,-.003,.92,7.15" exact
bash .tmp/tracks2/slot.sh $B/val.py 24 .28 800 1 real surr exact
r 24 2400000 .2 "$C"
r 24 600000 .14 w2v
r 48 600000 .14 w2v
r 24 2400000 .14 w2v
r 24 2400000 .2 exact
r 48 1200000 .2 "$c" 
r 48 1200000 .2 exact
r 48 1200000 .14 w2v
