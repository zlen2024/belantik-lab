cd /c/Users/MuhamadDanielHakimiB/Desktop/master/projects/word-energy; S=.tmp/tracks7/slot.sh; T=../../../.tmp/tracks7
for i in 1 2 3 4; do bash $S $T/P4/train.py p56_D96_s1; [ $? = 3 ] || break; done; bash $S $T/P4/train.py score
for t in soft final; do for q in 99 100 101 102; do a=""; for k in 0 .5 .75 1 1.25; do a="$a $t:$k:$q"; done; for i in 1 2 3; do bash $S $T/P5/trace.py $a; [ $? = 3 ] || break; done; done; done
