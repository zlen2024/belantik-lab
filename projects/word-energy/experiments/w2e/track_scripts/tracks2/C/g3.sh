P=/c/Users/MuhamadDanielHakimiB/Desktop/master/projects/word-energy/.tmp/tracks2/C
bash $P/q.sh g1 fit.py 1000 24 600 w2v .1,.14,.2 0 + 1000 24 600 own .2,.4 0 + 5000 24 600 w2v .14,.28 0 + 5000 24 600 own .28,.56 0 + 5000 24 2400 w2v .05,.1,.2 0 + 5000 24 2400 own .1,.2 0
bash $P/q.sh g3 fit.py 5000 24 4800 w2v .05,.1,.2 0 + 5000 24 4800 own .14,.28 0
bash $P/q.sh g4 fit.py 10000 24 2400 w2v .1,.2 0 + 10000 24 2400 own .2,.4 0 + 5000 48 2400 w2v .07,.14 0 + 5000 48 2400 own .2 0
bash $P/q.sh g5 fit.py 10000 24 9600 w2v .07,.14 0 + 10000 24 9600 own .2 0
