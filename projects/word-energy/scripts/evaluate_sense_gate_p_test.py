"""One-time synthetic TEST evaluation of the test-P checkpoints (Pindaan 5, user decision 22 Nov 2026).

Evaluates the frozen stage1v2p-{C,D}-seed{17,29,43} final checkpoints on the planted-polysemy v2
(N_POLY=8) test split with the same gates and readout as validation: readout fitted on train, scored
on test. Refuses to run if a finished run of this name already exists (the test is opened once).
"""
from pathlib import Path
import json, sys
import mlflow, numpy as np
from mlflow.tracking import MlflowClient
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts.audit_text8_canonical_evaluator import artifact_dir
from scripts.check_sense_gate_oracle_witness import evaluate
from scripts.run_sense_gate_p import ARMS_P, N_POLY
from word_energy.planted_polysemy import make_corpus_v2
from word_energy.sense_gate_training import SEEDS
from word_energy.star_posterior import StarPosterior, unary_logits
from word_energy.tracking import RunContract, log_contract, tracking_uri
from scipy.special import expit, softmax

RUN_NAME = 'stage1v2p-synthetic-test-once'
EPS = 1e-3


def main():
    mlflow.set_tracking_uri(tracking_uri()); client = MlflowClient(); exp = client.get_experiment_by_name('word-energy-sense-mechanism-gate')
    if client.search_runs([exp.experiment_id], f"tags.mlflow.runName = '{RUN_NAME}'"):
        raise SystemExit('synthetic test already opened; refusing to evaluate again')
    corpus = make_corpus_v2(N_POLY); splits = corpus['splits']
    test_view = dict(corpus, splits={'train': splits['train'], 'validation': splits['test']})   # evaluate() scores 'validation'
    rows = {}
    for arm in ARMS_P:
        for seed in SEEDS:
            run = client.search_runs([exp.experiment_id], f"tags.mlflow.runName = 'stage1v2p-{arm}-seed{seed}' and attributes.status = 'FINISHED'", order_by=['start_time DESC'])[0]
            root = artifact_dir(client, run.info.run_id); res = json.loads((root/'results.json').read_text())
            with np.load(root/'results/checkpoint.npz', allow_pickle=False) as z:
                p = {k: z[k] for k in z.files}
            logits = unary_logits(p['biases'], p['internal']); g = 6.0*expit(float(p['strength']))*softmax(p['interaction'])
            assert np.allclose(g, res['final_g'], atol=1e-12)
            tag = f'test-{arm}-{seed}-{res["checkpoint_sha256"][:16]}'
            native = evaluate(StarPosterior(logits, g, tag), test_view, 'native')
            eps = evaluate(StarPosterior(logits, EPS*g, tag), test_view, 'lambda_eps')
            zero = evaluate(StarPosterior(logits, 0*g, tag), test_view, 'g_zero')
            gate = {'G1': native['G1_poly'] >= .5, 'G2': native['G2']['pass'], 'sense': native['sense_ridge_standardized'] >= .8}
            rows[f'{arm}:{seed}'] = {'run_id': run.info.run_id, 'checkpoint_sha256': res['checkpoint_sha256'], 'native': native,
                                     'lambda_eps_descriptive': eps, 'g_zero': zero, 'gate': gate, 'pass': bool(all(gate.values())),
                                     'validation_pass': res['arm_seed_pass']}
    counts = {a: sum(rows[f'{a}:{s}']['pass'] for s in SEEDS) for a in ARMS_P}
    result = {'split': 'test', 'generator': corpus['config'], 'test_hashes': {k: v for k, v in corpus['hashes'].items() if k.startswith('test.')},
              'pass_counts': counts, 'arm_pass': {a: counts[a] >= 2 for a in ARMS_P}, 'rows': rows,
              'limitations': 'synthetic test opened once after exploratory test P; classical CPU; no natural text, THRML or hardware'}
    mlflow.set_experiment('word-energy-sense-mechanism-gate')
    with mlflow.start_run(run_name=RUN_NAME) as run:
        mlflow.set_tags({'test_split_read': 'true', 'stage': 'stage1v2p-test'})
        log_contract(mlflow, RunContract('classical', 'cpu_gpu_simulator', 'test-P Ising6 star checkpoints C/D on synthetic test', 'score/posterior as in Pindaan 2',
                     'spins {-1,+1}', 'beta=1 absorbed', 'exact enumeration, no sampler', 0, corpus['hashes']['test.cues'],
                     'planted-polysemy v2 N_POLY=8: readout fit on train, scored on test (opened once)', 'star: 1 center + k in {2,3,4} leaves; center degree 5+k',
                     result['limitations']), {k: v for k, v in result.items() if k != 'rows'})
        mlflow.log_dict(result, 'results.json')
        mlflow.log_artifact(str(Path(__file__)), 'source_snapshot')
        print('RUN', run.info.run_id)
        print(json.dumps({'pass_counts': counts, 'rows': {k: {'pass': v['pass'], 'S_poly': v['native']['G2']['S_poly'], 'S_mono': v['native']['G2']['S_mono'],
                                                              'G1': v['native']['G1_poly'], 'sense': v['native']['sense_ridge_standardized'],
                                                              'sense_g0': v['g_zero']['sense_ridge_standardized']} for k, v in rows.items()}}, indent=1))


if __name__ == '__main__':
    main()
