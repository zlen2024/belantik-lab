"""Pindaan 8 orchestration: Du-f (alpha = 1) frequency and sense tests, then the frozen decision rule.

Usage: run_duf.py [PW_DATA_RUN]   (without PW_DATA_RUN the pseudoword training windows are built first)
  1. stage2-{Duf,V1uf}-seed{17,29,43} on Stage 2 data 3ee7af80...  -> audit_sense_gate_duf.py (A1, F_pass)
  2. pw3b-{Du,Duf}-seed{17,29,43} on PW_DATA_RUN                    -> evaluate_pseudoword_models.py (A2, S_pass)
  decision (frozen):
    F_pass and S_pass      -> 'hijack_cause_and_sense_signal': frequency hijack explained the flat Du posterior and
                              the star posterior separates pseudoword origins at 50:50 at this scale. Next: B
                              comparisons (R0-R3) with the same fixture; SemCor stays closed (separate user decision).
    F_pass and not S_pass  -> 'hijack_removed_no_sense_signal': the star posterior with full prior does not separate
                              origins; move to B (explicit sense variable). No further Du iterations.
    not F_pass             -> 'frequency_prediction_failed': critic checkpoint before any interpretation of A2.
"""
from pathlib import Path
import json, subprocess, sys
import mlflow
from mlflow.tracking import MlflowClient
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts.audit_text8_canonical_evaluator import artifact_dir
from word_energy.sense_gate_training import SEEDS
from word_energy.tracking import RunContract, log_contract, tracking_uri

STAGE2_DATA = '3ee7af80e7734913a622d451a349a6c0'


def call(*args):
    out = subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, capture_output=True, text=True)
    sys.stdout.write(out.stdout[-4000:]); sys.stdout.flush()
    if out.returncode:
        sys.stderr.write(out.stderr[-4000:]); raise SystemExit(f'failed: {args}')
    return [l.split()[1] for l in out.stdout.splitlines() if l.startswith('RUN ')]


def main(pw_data_run=None):
    if pw_data_run is None:
        pw_data_run = call(ROOT/'scripts/build_pseudoword_training_windows.py')[-1]
    for seed in SEEDS:
        for arm in ('Duf', 'V1uf'):
            call(ROOT/'scripts/train_sense_gate_stage2.py', arm, seed, STAGE2_DATA)
    a1 = call(ROOT/'scripts/audit_sense_gate_duf.py')[-1]
    for seed in SEEDS:
        for arm in ('Du', 'Duf'):
            call(ROOT/'scripts/train_sense_gate_stage2.py', arm, seed, pw_data_run)
    a2 = call(ROOT/'scripts/evaluate_pseudoword_models.py', pw_data_run)[-1]
    mlflow.set_tracking_uri(tracking_uri()); client = MlflowClient()
    f = json.loads((artifact_dir(client, a1)/'results.json').read_text())['predictions']
    s = json.loads((artifact_dir(client, a2)/'results.json').read_text())['predictions']
    verdict = ('hijack_cause_and_sense_signal' if f['F_pass'] and s['S_pass'] else 'hijack_removed_no_sense_signal' if f['F_pass']
               else 'frequency_prediction_failed')
    decision = {'a1_run': a1, 'a2_run': a2, 'pw_data_run': pw_data_run, 'F': f, 'S': s, 'verdict': verdict, 'semcor_opened': False}
    mlflow.set_experiment('word-energy-sense-mechanism-gate')
    with mlflow.start_run(run_name='duf-decision') as run:
        log_contract(mlflow, RunContract('classical', 'cpu_gpu_simulator', 'Pindaan 8 decision (Du-f)', 'see source runs', 'spins {-1,+1} / vectors',
                     'beta=1 absorbed', 'exact enumeration, no sampler', 0, f'{STAGE2_DATA}+{pw_data_run}', 'fit articles only; SemCor untouched',
                     'see source runs', 'label-free frequency test + pseudoword sense test'), decision)
        mlflow.log_dict(decision, 'decision.json'); print('RUN', run.info.run_id); print(json.dumps(decision, indent=1))


if __name__ == '__main__':
    main(*sys.argv[1:2])
