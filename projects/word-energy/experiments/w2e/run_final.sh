#!/bin/bash
# Seeds 29 and 43 at the lr chosen on seed 17 (lr_selection.json); seed 17 reuses its tuning run.
cd "$(dirname "$0")/../.."
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1" MLFLOW_DISABLE_AGENT_HINT=1
PY=.venv/Scripts/python.exe
for arm in B J0 sharedJ J0K11 sgns_u6 sgns_u5 sgns_t11; do
  lr=$($PY -c "import json;print(json.load(open('experiments/w2e/dev/lr_selection.json'))['$arm']['lr'])")
  for seed in 29 43; do echo "$arm $seed $lr"; done
done | xargs -P 4 -L 1 bash -c '.venv/Scripts/python.exe scripts/w2e_cli.py run-arm --arm $0 --seed $1 --lr $2 > experiments/w2e/logs/final_$0_$1.log 2>&1'
echo FINAL_DONE
