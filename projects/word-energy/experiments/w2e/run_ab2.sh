#!/bin/bash
# A/B-2 (prereg notes/W2E_PREREG_PHASE_AB2.md): tuning grid on seed 17, then seeds 29/43 at selected lr.
cd "$(dirname "$0")/../.."
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1" MLFLOW_DISABLE_AGENT_HINT=1
PY=.venv/Scripts/python.exe
for arm in B_signed sgns_sb11; do for lr in 0.003 0.01 0.03 0.1; do echo "$arm 17 $lr"; done; done | \
 xargs -P 4 -L 1 bash -c '.venv/Scripts/python.exe scripts/w2e_cli.py run-arm --arm $0 --seed $1 --lr $2 > experiments/w2e/logs/ab2_tune_$0_$2.log 2>&1'
$PY - <<'PY'
import json,sys
sys.path.insert(0,'.')
from pathlib import Path
from word_energy.w2e import experiment as X
out=Path('experiments/w2e/dev'); sel={}
for arm in ('B_signed','sgns_sb11'):
    rows=[json.loads((X.run_dir(out,arm,17,lr)/'done.json').read_text()) for lr in X.LR_GRID]
    b=min(rows,key=lambda r:(r['ce_T'],r['lr']))
    sel[arm]={'lr':b['lr'],'ce_T':b['ce_T'],'grid':{str(r['lr']):r['ce_T'] for r in rows},'edge':b['lr'] in (X.LR_GRID[0],X.LR_GRID[-1])}
(out/'lr_selection_ab2.json').write_text(json.dumps(sel,indent=2))
PY
for arm in B_signed sgns_sb11; do lr=$($PY -c "import json;print(json.load(open('experiments/w2e/dev/lr_selection_ab2.json'))['$arm']['lr'])"); for seed in 29 43; do echo "$arm $seed $lr"; done; done | \
 xargs -P 4 -L 1 bash -c '.venv/Scripts/python.exe scripts/w2e_cli.py run-arm --arm $0 --seed $1 --lr $2 > experiments/w2e/logs/ab2_final_$0_$1.log 2>&1'
echo AB2_DONE
