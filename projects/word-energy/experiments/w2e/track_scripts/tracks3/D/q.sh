W=C:/Users/MuhamadDanielHakimiB/Desktop/master/projects/word-energy/.tmp/tracks3/D; s="bash .tmp/tracks3/slot.sh"
while read -r l; do [ -z "$l" ] && continue; echo "## $l"; $s $W/$l; done < $1
