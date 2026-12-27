R=/c/Users/MuhamadDanielHakimiB/Desktop/master/projects/word-energy; J=$1
for n in $(seq 1 ${2:-12}); do bash $R/.tmp/tracks2/slot.sh "C:/Users/MuhamadDanielHakimiB/Desktop/master/projects/word-energy/.tmp/tracks2/D/tr.py" $J > $R/.tmp/tracks2/D/$J.log 2>&1
 left=$(while read -r l; do grep -qF "\"$l\"" $R/.tmp/tracks2/D/res.jsonl || echo x; done < $R/.tmp/tracks2/D/$J | wc -l); [ "$left" = 0 ] && break; done
echo $J left $left; tail -3 $R/.tmp/tracks2/D/$J.log
