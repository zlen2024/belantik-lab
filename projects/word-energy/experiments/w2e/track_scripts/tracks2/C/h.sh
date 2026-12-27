P=/c/Users/MuhamadDanielHakimiB/Desktop/master/projects/word-energy/.tmp/tracks2/C
bash $P/q.sh h1 fit.py 5000 48 4800 w2v .07,.1,.14,.2 0 + 5000 48 4800 own .2,.28,.4 0
bash $P/q.sh h2 fit.py 5000 24 9600 w2v .07,.14 0 + 5000 24 9600 own .2 0 + 5000 24 4800 own .4 0 + 5000 24 4800 own .28 0 1024 + 5000 24 4800 w2v .1 0 1024
bash $P/q.sh h3 fit.py 10000 48 9600 w2v .07,.14 0 + 10000 48 9600 own .28 0
bash $P/q.sh h4 fit.py 5000 24 4800 w2v .1 0 256 500 + 5000 24 4800 own .28 0 256 500 + 5000 24 4800 w2v .1 0 256 2000 + 5000 24 4800 own .28 0 256 2000 + 5000 24 4800 w2v .1 1 + 5000 24 4800 own .28 1
bash $P/q.sh h5 fit.py 5000 48 9600 w2v .07,.14 0 + 5000 48 9600 own .2 0
