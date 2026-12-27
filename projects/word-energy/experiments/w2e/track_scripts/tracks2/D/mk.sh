P=600000
{ for s in 0 1; do for D in 96 288; do for t in chain:1.5 chain:2 skip:.6,.6 ladder:.7,.7 ladder:1,1 grid4:.5,.5 grid4:.7,.7 tree3:1 tree8:.7; do echo "$t $D .2 $s $P 1"; done; done; done; } > j1
{ for s in 0 1; do for D in 24 48 96 192 288; do for l in .07 .1 .14; do echo "w2v $D $l $s $P 1"; done; for l in .1 .14 .2; do echo "rigid $D $l $s $P 1"; done; for l in .14 .2 .28 .4; do echo "chain:1 $D $l $s $P 1"; done; done; done; } > j2
