#!/bin/bash
# launch.sh: runs the listed jobs, 4 at a time, on Modal. One line per job on stdin.
cd /c/Users/MuhamadDanielHakimiB/Desktop/master/projects/word-energy; export PYTHONUTF8=1 MSYS_NO_PATHCONV=1; mkdir -p .tmp/tracks/M/logs_chain
job(){ n=$(echo "$*" | tr ' ,' '_-' | tr -d '-' | head -c 80); timeout 3500 modal run --detach experiments/w2e/sgns_chain_v1/modal_train.py $* > .tmp/tracks/M/logs_chain/$n.log 2>&1; echo "exit $? | $* | $(grep -o '"usd_estimate": [0-9.]*' .tmp/tracks/M/logs_chain/$n.log) $(grep -o '"wall": [0-9.]*' .tmp/tracks/M/logs_chain/$n.log)"; }
while read -r l; do [ -z "$l" ] && continue; job $l < /dev/null & sleep 4; while [ $(jobs -rp | wc -l) -ge 4 ]; do sleep 2; done; done; wait
