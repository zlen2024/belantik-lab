"""Pindaan 8 part A2 data: trainer-format windows from the validated V3b pseudoword fixture.

Frozen spec (committed before the first run):
  source : V3b run de1e071003594d52a4f055e71a885cfd (dataset/pseudoword_v3b_windows.npz, hashes checked against
           fixture.json). Merged windows (b -> a), so each pseudoword token a carries both origins.
  train  : 200,000 PW-TRAIN windows drawn uniformly without replacement, seed 20261128 (same size as Stage 2).
  gate   : 20,000 PW-EVAL windows drawn the same way (used only for the descriptive Pindaan 7 gates).
  pool   : pool_center_counts = center counts over ALL PW-TRAIN windows (no PW-EVAL leak, unlike Stage 2).
  The pseudoword AUC itself is scored later on ALL PW-EVAL target occurrences (evaluate_pseudoword_models.py).
No SemCor or holdout article is read.
"""
from pathlib import Path
import json, sys, tempfile
import mlflow, numpy as np
from mlflow.tracking import MlflowClient
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from word_energy.text8_development import sha_array
from word_energy.tracking import RunContract, log_contract, tracking_uri

V3B_RUN = 'de1e071003594d52a4f055e71a885cfd'; SEED = 20261128; N_TRAIN = 200_000; N_GATE = 20_000; V = 2000


def load_v3b(client):
    info = json.loads(Path(client.download_artifacts(V3B_RUN, 'fixture.json')).read_text())
    with np.load(client.download_artifacts(V3B_RUN, 'dataset/pseudoword_v3b_windows.npz'), allow_pickle=False) as z:
        D = {k: z[k] for k in z.files}
    if any(sha_array(D[k]) != h for k, h in info['hashes'].items()):
        raise ValueError('V3b window hash mismatch')
    return info, D


def main():
    mlflow.set_tracking_uri(tracking_uri()); client = MlflowClient(); info, D = load_v3b(client); rng = np.random.default_rng(SEED)
    tr = np.sort(rng.choice(len(D['train_center']), N_TRAIN, replace=False)); ga = np.sort(rng.choice(len(D['eval_center']), N_GATE, replace=False))
    data = {}
    for f in ('center', 'cues', 'k', 'doc'):
        data[f'train_{f}'] = D[f'train_{f}'][tr]; data[f'gate_{f}'] = D[f'eval_{f}'][ga]
    data['pool_center_counts'] = np.bincount(D['train_center'], minlength=V)
    cfg = {'source_run': V3B_RUN, 'seed': SEED, 'n_train': N_TRAIN, 'n_gate': N_GATE, 'vocabulary_sha256': info['vocabulary_sha256'],
           'hashes': {k: sha_array(v) for k, v in data.items()}, 'pool': 'all PW-TRAIN merged windows',
           'merged_b_ids': [p['b'] for p in info['pairs']],
           'limits': 'V3b merged corpus (pseudowords); PW-EVAL subsample used only for descriptive gates'}
    mlflow.set_experiment('word-energy-sense-mechanism-gate')
    with mlflow.start_run(run_name='pw3b-train-windows') as run:
        mlflow.set_tag('model_family', 'pseudoword_train_windows')
        log_contract(mlflow, RunContract('classical', 'cpu_gpu_simulator', 'pseudoword_train_windows', 'no model', 'token IDs', 'not applicable',
                     'seeded subsample', SEED, V3B_RUN, '200k PW-TRAIN train / 20k PW-EVAL gate; holdout and SemCor untouched', 'no graph', cfg['limits']),
                     {k: v for k, v in cfg.items() if k != 'hashes'})
        mlflow.log_dict(cfg, 'config.json')
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'windows.npz'; np.savez_compressed(p, **data); mlflow.log_artifact(str(p), 'dataset')
        mlflow.log_artifact(str(Path(__file__)), 'source_snapshot')
        print('RUN', run.info.run_id)


if __name__ == '__main__':
    main()
