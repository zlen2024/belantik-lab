#!/bin/bash
# Frozen tuning grid (prereg §1): 7 arms x 4 lr on seed 17, 4 parallel single-thread jobs.
cd "$(dirname "$0")/../.."
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1" MLFLOW_DISABLE_AGENT_HINT=1
for arm in B J0 sharedJ J0K11 sgns_u6 sgns_u5 sgns_t11; do for lr in 0.003 0.01 0.03 0.1; do echo "$arm $lr"; done; done | \
 xargs -P 4 -L 1 bash -c '.venv/Scripts/python.exe scripts/w2e_cli.py run-arm --arm $0 --seed 17 --lr $1 > experiments/w2e/logs/tune_$0_$1.log 2>&1'
echo TUNING_DONE
