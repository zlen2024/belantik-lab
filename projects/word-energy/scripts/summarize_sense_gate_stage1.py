"""Stage 1 decision per SENSE_MECHANISM_GATE_PROTOCOL.md §5.4 (validation only).

Usage: summarize_sense_gate_stage1.py [v1 | v2 CHECK_RUN_ID]. v2 (Pindaan 3) reads the witness from the
preference/oracle/witness check run and adds its design-validity condition."""
from pathlib import Path
import json, sys
import mlflow
from mlflow.tracking import MlflowClient
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts.audit_text8_canonical_evaluator import artifact_dir
from word_energy.sense_gate_training import ARMS, SEEDS
from word_energy.tracking import RunContract, log_contract, tracking_uri

WITNESS_RUN = '625db83cad404377b51cfaf038fd7429'


def interpret(passed, witness_ok):
    if passed['H'] or passed['A']:
        return 'INVALID: H or A passed; synthetic does not reproduce the historical failure; supports data/cue hypothesis; no W/O conclusion'
    b, c, d = passed['B'], passed['C'], passed['D']
    if c and not b: return 'W sufficient, O not'
    if b and not c: return 'O sufficient, W not'
    if b and c: return 'W and O each sufficient'
    if d: return 'W and O both required'
    return 'all arms fail; witness passes: training/objective does not find an existing solution' if witness_ok else 'all fail and witness fails: model class incapable'


def main(generator='v1', check_run=None):
    prefix = 'stage1' if generator == 'v1' else 'stage1v2'; witness_run = WITNESS_RUN if generator == 'v1' else check_run
    mlflow.set_tracking_uri(tracking_uri()); client = MlflowClient()
    exp = client.get_experiment_by_name('word-energy-sense-mechanism-gate')
    rows = {}
    for arm in ARMS:
        for seed in SEEDS:
            runs = client.search_runs([exp.experiment_id], f"tags.mlflow.runName = '{prefix}-{arm}-seed{seed}' and attributes.status = 'FINISHED'", order_by=['start_time DESC'])
            if not runs:
                raise RuntimeError(f'missing finished run {arm} {seed}')
            res = json.loads((artifact_dir(client, runs[0].info.run_id)/'results.json').read_text())
            rows[f'{arm}:{seed}'] = {'run_id': runs[0].info.run_id, 'pass': res['arm_seed_pass'], 'gate': res['gate'], 'G1': res['native']['G1_poly'],
                                     'S_poly': res['native']['G2']['S_poly'], 'S_mono': res['native']['G2']['S_mono'],
                                     'between_cluster_tv': res['native']['between_cluster_tv_median'], 'sense': res['native']['sense_ridge_standardized'],
                                     'sense_lambda_eps': res['lambda_eps_descriptive']['sense_ridge_standardized'], 'cue_mean_spin_ridge': res['cue_mean_spin_ridge'],
                                     'final_lambda': res['final_lambda'], 'modes_poly': res['native']['local_modes_ge2_poly'], 'modes_mono': res['native']['local_modes_ge2_mono']}
    counts = {arm: sum(rows[f'{arm}:{s}']['pass'] for s in SEEDS) for arm in ARMS}
    passed = {arm: counts[arm] >= 2 for arm in ARMS}
    w = json.loads((artifact_dir(client, witness_run)/'results.json').read_text())
    witness_ok = all(v['witness_pass'] for v in w['witness'].values())
    if generator == 'v2' and not w.get('design_valid'):
        raise RuntimeError('v2 design-validity check did not pass; Stage 1 v2 must not be interpreted')
    decision = {'generator': generator, 'witness_run': witness_run, 'pass_counts': counts, 'arm_pass': passed, 'validity_H_A_fail': not (passed['H'] or passed['A']), 'witness_pass': witness_ok,
                'interpretation': interpret(passed, witness_ok), 'selected_arms_for_test': [a for a in 'BCD' if passed[a]] if not (passed['H'] or passed['A']) else [],
                'rows': rows}
    mlflow.set_experiment('word-energy-sense-mechanism-gate')
    with mlflow.start_run(run_name=f'{prefix}-summary') as run:
        log_contract(mlflow, RunContract('classical', 'cpu_gpu_simulator', 'Stage 1 summary over 15 Ising6 star runs', 'see source runs', 'spins {-1,+1}', 'beta=1 absorbed',
                     'exact enumeration, no sampler', 0, 'see source runs', f'planted-polysemy {generator} validation; test unread', 'see source runs',
                     'synthetic development decision; no test, THRML or hardware'), decision)
        mlflow.log_dict(decision, 'decision.json')
        print('RUN', run.info.run_id); print(json.dumps(decision, indent=1))


if __name__ == '__main__':
    main(*sys.argv[1:3])
