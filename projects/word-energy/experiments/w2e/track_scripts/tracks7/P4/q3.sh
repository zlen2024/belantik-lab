cd /c/Users/MuhamadDanielHakimiB/Desktop/master/projects/word-energy; S=.tmp/tracks7/slot.sh; T=../../../.tmp/tracks7/P4
for n in p56_D192_s2 p56_D192_s3 p112_D96_s2 p112_D96_s3; do for i in 1 2 3 4 5 6 7 8; do bash $S $T/train.py $n; [ $? = 3 ] || break; done; done; bash $S $T/train.py score
