"""Pindaan 7 orchestration: train Du and V1u x seeds 17/29/43 on DATA_RUN, then apply the frozen decision rule.

Usage: run_sense_gate_stage2_untied.py DATA_RUN [summary-only]
  pass      : in >= 2/3 seeds G1, G2, G3 pass and final S_native > S_init (same seed) -> R supported;
              SemCor still needs a separate user decision and a frozen evaluator amendment.
  fail      : median final S_native over the 3 seeds <= .05 -> reject the center-prediction star mechanism.
  ambiguous : anything else -> critic checkpoint, SemCor stays closed.
"""
from pathlib import Path
import json, subprocess, sys
import mlflow, numpy as np
from mlflow.tracking import MlflowClient
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts.audit_text8_canonical_evaluator import artifact_dir
from word_energy.sense_gate_training import SEEDS
from word_energy.tracking import RunContract, log_contract, tracking_uri

ARMS_ORDER = ('Du', 'V1u')


def latest(client, exp, name):
    run = client.search_runs([exp.experiment_id], f"tags.mlflow.runName = '{name}' and attributes.status = 'FINISHED'", order_by=['start_time DESC'])[0]
    return run.info.run_id, json.loads((artifact_dir(client, run.info.run_id)/'results.json').read_text())


def main(data_run, train=True):
    if train:
        for seed in SEEDS:
            for arm in ARMS_ORDER:
                code = subprocess.call([sys.executable, str(ROOT/'scripts/train_sense_gate_stage2.py'), arm, str(seed), data_run], cwd=ROOT)
                if code:
                    raise SystemExit(f'training failed: {arm} {seed} exit {code}')
    mlflow.set_tracking_uri(tracking_uri()); client = MlflowClient(); exp = client.get_experiment_by_name('word-energy-sense-mechanism-gate')
    rows = {}
    for arm in ARMS_ORDER + ('D', 'V1'):
        for seed in SEEDS:
            rid, res = latest(client, exp, f'stage2-{arm}-seed{seed}'); row = {'run_id': rid, 'loss_last100_mean': res['loss_last100_mean']}
            if 'gates' in res:
                row.update(S_native=res['gates']['S_native'], G1=res['gates']['G1'], gate_pass=res['gate_pass'])
            if arm == 'Du':
                row.update(S_init=res['S_init'], S_above_init=res['S_above_init'], S_uniform_center=res['gates']['S_uniform_center'],
                           S_trajectory=[g['S_native'] for g in res['gate_trajectory']])
            rows[f'{arm}:{seed}'] = row
    du = [rows[f'Du:{s}'] for s in SEEDS]
    n_pass = sum(r['gate_pass'] and r['S_above_init'] for r in du); median_s = float(np.median([r['S_native'] for r in du]))
    verdict = 'pass' if n_pass >= 2 else 'fail' if median_s <= .05 else 'ambiguous'
    decision = {'data_run': data_run, 'rows': rows, 'Du_seeds_passing': n_pass, 'Du_median_S_native': median_s, 'verdict': verdict,
                'semcor_opened': False, 'note': 'pass permits only a separate user decision on SemCor (Pindaan 7)'}
    mlflow.set_experiment('word-energy-sense-mechanism-gate')
    with mlflow.start_run(run_name='stage2-untied-gate-summary') as run:
        log_contract(mlflow, RunContract('classical', 'cpu_gpu_simulator', 'stage2 untied (Pindaan 7) gate summary', 'see source runs', 'spins {-1,+1} / vectors',
                     'beta=1 absorbed', 'exact enumeration, no sampler', 0, data_run, 'stage2 gate windows (fit articles); SemCor untouched', 'see source runs',
                     'label-free decision for hypothesis R'), decision)
        mlflow.log_dict(decision, 'decision.json'); print('RUN', run.info.run_id); print(json.dumps(decision, indent=1))


if __name__ == '__main__':
    main(sys.argv[1], train=sys.argv[2:] != ['summary-only'])
