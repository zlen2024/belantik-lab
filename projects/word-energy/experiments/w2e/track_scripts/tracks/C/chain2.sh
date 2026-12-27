until [ -s .tmp/tracks/C/p3.log ]; do sleep 3; done
bash .tmp/tracks/slot.sh C:/Users/MuhamadDanielHakimiB/Desktop/master/projects/word-energy/.tmp/tracks/C/learn.py 24 3 0 chain:0:own,chain:.75:own,chain:1:own .28 keep > .tmp/tracks/C/c3a.log 2>&1
bash .tmp/tracks/slot.sh C:/Users/MuhamadDanielHakimiB/Desktop/master/projects/word-energy/.tmp/tracks/C/c3.py > .tmp/tracks/C/c3b.log 2>&1
bash .tmp/tracks/slot.sh C:/Users/MuhamadDanielHakimiB/Desktop/master/projects/word-energy/.tmp/tracks/C/learn.py 24 3 1,2 chain:0:own,chain:.75:own,chain:1:own,w2v:: .28 > .tmp/tracks/C/c3c.log 2>&1
bash .tmp/tracks/slot.sh C:/Users/MuhamadDanielHakimiB/Desktop/master/projects/word-energy/.tmp/tracks/C/learn.py 24 3 0,1,2 w2v:: .14,.2 >> .tmp/tracks/C/c3c.log 2>&1
bash .tmp/tracks/slot.sh C:/Users/MuhamadDanielHakimiB/Desktop/master/projects/word-energy/.tmp/tracks/C/noise.py 32 4 1,2 chain:1:own:4,chain:0:own:4,chain:.5:pool:4 .2,.28 > .tmp/tracks/C/n2.log 2>&1
