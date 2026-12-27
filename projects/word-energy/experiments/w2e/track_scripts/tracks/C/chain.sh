bash .tmp/tracks/slot.sh C:/Users/MuhamadDanielHakimiB/Desktop/master/projects/word-energy/.tmp/tracks/C/learn.py 32 4 0,1,2 chain:0:own,chain:.5:own,chain:1:own,ladder:.5:own .28,.4 > .tmp/tracks/C/s1.log 2>&1
bash .tmp/tracks/slot.sh C:/Users/MuhamadDanielHakimiB/Desktop/master/projects/word-energy/.tmp/tracks/C/strip.py 1 1 2 own .28 16,64,128 4000 > .tmp/tracks/C/st1.log 2>&1
bash .tmp/tracks/slot.sh C:/Users/MuhamadDanielHakimiB/Desktop/master/projects/word-energy/.tmp/tracks/C/noise.py 32 4 0 chain:0:pool:1,chain:.5:pool:1,chain:.5:own:1,chain:1:own:1,ladder:.5:own:1,chain:0:own:1,chain:1:own:4 .2,.28 > .tmp/tracks/C/n1.log 2>&1
bash .tmp/tracks/slot.sh C:/Users/MuhamadDanielHakimiB/Desktop/master/projects/word-energy/.tmp/tracks/C/strip.py 2 .5 2 own .28 16,64,128 4000 > .tmp/tracks/C/st2.log 2>&1
bash .tmp/tracks/slot.sh C:/Users/MuhamadDanielHakimiB/Desktop/master/projects/word-energy/.tmp/tracks/C/place2d.py 4 2 110 1 > .tmp/tracks/C/p2.log 2>&1
bash .tmp/tracks/slot.sh C:/Users/MuhamadDanielHakimiB/Desktop/master/projects/word-energy/.tmp/tracks/C/learn.py 32 4 0,1,2 w2v::,chain:0:pool,chain:.5:pool,ladder:.5:pool .2,.28 > .tmp/tracks/C/s2.log 2>&1
bash .tmp/tracks/slot.sh C:/Users/MuhamadDanielHakimiB/Desktop/master/projects/word-energy/.tmp/tracks/C/place2d.py 4 3 110 1 > .tmp/tracks/C/p3.log 2>&1
