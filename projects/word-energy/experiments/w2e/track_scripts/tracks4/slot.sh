#!/bin/bash
# bash slot.sh script.py args...   Runs from experiments/w2e/sgns_vocab5k_v1, max 4 at once over all tracks, 300 s limit.
R=/c/Users/MuhamadDanielHakimiB/Desktop/master/projects/word-energy; L=$R/.tmp/tracks4
while :; do for i in 1 2 3 4; do
  if mkdir $L/slot$i 2>/dev/null; then trap "rmdir $L/slot$i" EXIT; break 2; fi
  # a slot older than 7 min is stale (jobs are limited to 5 min)
  [ -n "$(find $L/slot$i -maxdepth 0 -mmin +7 2>/dev/null)" ] && rmdir $L/slot$i 2>/dev/null
done; sleep 3; done
cd $R/experiments/w2e/sgns_vocab5k_v1; export OMP_NUM_THREADS=2 PYTHONUTF8=1 PYTHONPATH=. XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2"
timeout 300 $R/.venv/Scripts/python.exe "$@"
