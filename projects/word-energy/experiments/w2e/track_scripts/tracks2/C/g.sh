P=/c/Users/MuhamadDanielHakimiB/Desktop/master/projects/word-energy/.tmp/tracks2/C
until grep -q exit $P/first.log 2>/dev/null; do sleep 2; done
bash $P/q.sh g1 fit.py 1000 24 600 w2v .14 0 / 1000 24 600 own .4 0 / 5000 24 600 w2v .14,.28,.56 0 / 5000 24 600 own .4,.8 0 / 5000 24 2400 w2v .1,.2,.4 0
bash $P/q.sh g2 fit.py 5000 24 2400 own .28,.56,.8 0
