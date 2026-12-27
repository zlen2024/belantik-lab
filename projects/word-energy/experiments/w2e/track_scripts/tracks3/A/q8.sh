r="bash .tmp/tracks3/A/r.sh 1638400"
LIMIT=170 $r wideq8soft0:own:1.1:1,2:.1:.1 wideq8soft0:w2v:.4:1,2:.1:.1 wideq8soft2:w2v:.4:1,2:.1:.1 wideq8soft2:own:1.1:1,2:.1:.1
LIMIT=170 $r wide:own:.56:1,2:.1 wideq8soft0:own:1.1:0:.1:.1:1:0 widehard1:own:.56:0:.1
LIMIT=100 NB=8 $r wideq8soft0:surr:-13:0:.1:.1
