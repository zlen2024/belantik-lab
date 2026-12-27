P=/c/Users/MuhamadDanielHakimiB/Desktop/master/projects/word-energy/.tmp/tracks2/C
until grep -q exit $P/k1.log 2>/dev/null; do sleep 2; done
bash $P/q.sh k2 fitk.py 5000 48 4800 own@1.5 .28 0,1 1024 + 5000 48 4800 own@1 .28 1 1024 + 5000 48 4800 w2v .1 1 1024 + 5000 24 4800 own@1.5 .28 1 1024
bash $P/q.sh k3 fitk.py 10000 48 9600 own@1.5 .28 0 1024 + 10000 24 9600 own@1.5 .28 0 1024
until grep -q exit $P/k3.log 2>/dev/null; do sleep 2; done
bash $P/q.sh ana ana.py
