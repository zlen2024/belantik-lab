N=192; S=4096
for x in "chain:1.25 2" "chain:1.5 2" "chain:2 2" "chain:1.5 1" "chain:2 1" "skip:.6,.6 2" "skip:1,.4 2" "ladder:.7,.7 2" "ladder:.7,.7 1" "ladder:1,1 2" "ladder:1,1 1" "grid4:.5,.5 2" "grid4:.5,.5 1" "grid4:.7,.7 1" "tree3:1 2" "tree3:1 1" "tree8:.7 2" "tree8:.7 1"; do set -- $x
e="$(echo $1 | tr : _)-96-.2-0-600000-1"; echo "$1 $2 $e $N $S"; done
