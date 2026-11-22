"""Pindaan 5 (test P): run stage1v2p-{C,D}-seed{17,29,43} and apply the frozen interpretation.

Usage: run_sense_gate_p.py [summary-only]
"""
from pathlib import Path
import json, subprocess, sys
import mlflow
from mlflow.tracking import MlflowClient
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts.audit_text8_canonical_evaluator import artifact_dir
from word_energy.sense_gate_training import SEEDS
from word_energy.tracking import RunContract, log_contract, tracking_uri

N_POLY = 8
ARMS_P = ('C', 'D')


def interpret(rows):
    """Frozen table of Pindaan 5, applied per arm on the final checkpoint."""
    out = {}
    for arm in ARMS_P:
        r = [rows[f'{arm}:{s}'] for s in SEEDS]; passes = sum(x['pass'] for x in r)
        if passes >= 2:
            out[arm] = 'P supported: starting above the crossover lets the arm pass'
        elif sum(x['loss_learned'] < x['loss_bi'] for x in r) >= 2:
            out[arm] = 'Q supported: loss below Bi without separation even from high initial lambda'
        else:
            out[arm] = 'unresolved: loss stays at or above Bi'
    out['overall_P_supported'] = any(v.startswith('P supported') for k, v in out.items() if k in ARMS_P)
    return out


def main(run_training=True):
    if run_training:
        for seed in SEEDS:
            for arm in ARMS_P:
                code = subprocess.call([sys.executable, str(ROOT/'scripts/train_sense_gate.py'), arm, str(seed), 'v2p', str(N_POLY)], cwd=ROOT)
                if code:
                    raise SystemExit(f'training failed: {arm} {seed} exit {code}')
    mlflow.set_tracking_uri(tracking_uri()); client = MlflowClient(); exp = client.get_experiment_by_name('word-energy-sense-mechanism-gate')
    rows = {}
    for arm in ARMS_P:
        obj = 'O0' if arm == 'C' else 'O1'
        for seed in SEEDS:
            run = client.search_runs([exp.experiment_id], f"tags.mlflow.runName = 'stage1v2p-{arm}-seed{seed}' and attributes.status = 'FINISHED'", order_by=['start_time DESC'])[0]
            res = json.loads((artifact_dir(client, run.info.run_id)/'results.json').read_text()); last = res['extended_diagnostics'][-1]
            rows[f'{arm}:{seed}'] = {'run_id': run.info.run_id, 'pass': res['arm_seed_pass'], 'gate': res['gate'], 'S_poly': res['native']['G2']['S_poly'],
                                     'S_poly_sampler_median': last['S_poly_sampler']['median'], 'targets_separated': last['targets_between_sense_tv_ge_0.1'],
                                     'loss_learned': last['learned'][obj], 'loss_bi': last['Bi'][obj], 'loss_u_merge3': last['U_merge3'][obj],
                                     'final_lambda': res['final_lambda'], 'lambda_trajectory_head': res['lambda_trajectory'][:5]}
    decision = {'rows': rows, 'pass_counts': {a: sum(rows[f'{a}:{s}']['pass'] for s in SEEDS) for a in ARMS_P}, 'interpretation': interpret(rows)}
    mlflow.set_experiment('word-energy-sense-mechanism-gate')
    with mlflow.start_run(run_name='stage1v2p-summary') as run:
        log_contract(mlflow, RunContract('classical', 'cpu_gpu_simulator', 'test P summary over 6 Ising6 star runs', 'see source runs', 'spins {-1,+1}', 'beta=1 absorbed',
                     'exact enumeration, no sampler', 0, 'see source runs', 'planted-polysemy v2 validation; test unread', 'see source runs',
                     'synthetic development decision; no test, THRML or hardware'), decision)
        mlflow.log_dict(decision, 'decision.json')
        print('RUN', run.info.run_id); print(json.dumps(decision, indent=1))


if __name__ == '__main__':
    main(run_training=sys.argv[1:] != ['summary-only'])
