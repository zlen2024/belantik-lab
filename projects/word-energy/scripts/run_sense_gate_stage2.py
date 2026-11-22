"""Stage 2 orchestration (Pindaan 6): train C, D, V0, V1 x seeds 17/29/43 on DATA_RUN, then summarise gates.

Usage: run_sense_gate_stage2.py DATA_RUN [summary-only]
An Ising arm passes the label-free gate if G1, G2 and G3 pass on the final checkpoint in >= 2/3 seeds.
Only passing arms may proceed to evaluate_sense_gate_stage2_semcor.py (run separately, once).
"""
from pathlib import Path
import json, subprocess, sys
import mlflow
from mlflow.tracking import MlflowClient
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts.audit_text8_canonical_evaluator import artifact_dir
from word_energy.sense_gate_training import SEEDS
from word_energy.tracking import RunContract, log_contract, tracking_uri

ARMS_ORDER = ('C', 'D', 'V0', 'V1')


def main(data_run, train=True):
    if train:
        for seed in SEEDS:
            for arm in ARMS_ORDER:
                code = subprocess.call([sys.executable, str(ROOT/'scripts/train_sense_gate_stage2.py'), arm, str(seed), data_run], cwd=ROOT)
                if code:
                    raise SystemExit(f'training failed: {arm} {seed} exit {code}')
    mlflow.set_tracking_uri(tracking_uri()); client = MlflowClient(); exp = client.get_experiment_by_name('word-energy-sense-mechanism-gate')
    rows = {}
    for arm in ARMS_ORDER:
        for seed in SEEDS:
            run = client.search_runs([exp.experiment_id], f"tags.mlflow.runName = 'stage2-{arm}-seed{seed}' and attributes.status = 'FINISHED'", order_by=['start_time DESC'])[0]
            res = json.loads((artifact_dir(client, run.info.run_id)/'results.json').read_text())
            rows[f'{arm}:{seed}'] = {'run_id': run.info.run_id, 'loss_last100_mean': res['loss_last100_mean'], **({'gates': res['gates'], 'gate_pass': res['gate_pass']} if 'gates' in res else {})}
    passing = [a for a in ('C', 'D') if sum(rows[f'{a}:{s}']['gate_pass'] for s in SEEDS) >= 2]
    decision = {'data_run': data_run, 'rows': rows, 'gate_passing_arms': passing, 'proceed_to_semcor': bool(passing)}
    mlflow.set_experiment('word-energy-sense-mechanism-gate')
    with mlflow.start_run(run_name='stage2-gate-summary') as run:
        log_contract(mlflow, RunContract('classical', 'cpu_gpu_simulator', 'stage2 gate summary', 'see source runs', 'spins {-1,+1} / vectors', 'beta=1 absorbed',
                     'exact enumeration, no sampler', 0, data_run, 'stage2 gate windows (fit articles); SemCor untouched', 'see source runs', 'label-free gate decision'), decision)
        mlflow.log_dict(decision, 'decision.json'); print('RUN', run.info.run_id); print(json.dumps(decision, indent=1))


if __name__ == '__main__':
    main(sys.argv[1], train=sys.argv[2:] != ['summary-only'])
