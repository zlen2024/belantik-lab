cd /c/Users/MuhamadDanielHakimiB/Desktop/master/projects/word-energy; P=C:/Users/MuhamadDanielHakimiB/Desktop/master/projects/word-energy/.tmp/tracks2/B; export PYTHONDONTWRITEBYTECODE=1
while read -r name args; do [ -z "$name" ] && continue; bash .tmp/tracks2/slot.sh $P/$args < /dev/null > .tmp/tracks2/B/$name.txt 2>&1; echo "exit $?" >> .tmp/tracks2/B/$name.txt; done
