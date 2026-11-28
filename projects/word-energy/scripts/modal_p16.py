"""Pindaan 16 on Modal (CPU, parallel). Spec §16.5: pinned image, equivalence check before measurement, local MLflow.

Only the `word_energy/` source package and synthetic TRAIN arrays generated locally are sent; no PW, SemCor or holdout data.
Run from the project root with the project venv (modal installed there):
  .venv/Scripts/python -m modal run scripts/modal_p16.py --mode equiv   # needs the local run of the equivalence job first
  .venv/Scripts/python -m modal run scripts/modal_p16.py --mode all     # remaining jobs, logged as remote_simulator
"""
from pathlib import Path
import json, sys

import modal
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PINS = ['jax==0.12.0.1', 'jaxlib==0.12.0.1', 'numpy==2.5.4', 'optax==0.2.9', 'scipy==1.18.1']
EQUIV = (20261201, 'independent', 'IB2', 17); EQUIV_TOL = 1e-6

image = (modal.Image.debian_slim(python_version='3.13').pip_install(*PINS).env({'PYTHONPATH': '/root'})
         .add_local_dir(ROOT/'word_energy', remote_path='/root/word_energy', ignore=['**/__pycache__/**']))
app = modal.App('word-energy-p16-hshared', image=image)


@app.function(cpu=2.0, memory=2048, timeout=1200, retries=0)
def train_remote(arm, seed, center, cues, n_c, n_q):
    from word_energy.shared_topics_training import train_core
    return train_core(arm, seed, center, cues, n_c, n_q)


def _local():
    sys.path.insert(0, str(ROOT))
    from scripts import run_ising_b_shared as H
    return H


def _auc50(H, arm, seed, params, data):
    from scripts.run_ising_b import evaluate
    from word_energy.shared_topics_training import model
    post = evaluate(model(arm, seed, H.N_C, H.N_Q)[0], params, data['eval_center'], data['eval_cues'])[0]; pairs = H.make_pairs(data)
    return float(np.mean([H.aucs(post, pairs, w)['bal'] for w in pairs if data['group'][w] == 1]))


@app.local_entrypoint()
def main(mode: str = 'equiv'):
    H = _local()
    import mlflow
    from mlflow.tracking import MlflowClient
    from word_energy.tracking import tracking_uri
    mlflow.set_tracking_uri(tracking_uri()); client = MlflowClient(); exp = client.get_experiment_by_name(H.EXPERIMENT)
    if mode == 'equiv':
        g, cond, arm, seed = EQUIV; data = H.generate16(g, cond)
        _, local_res, local_p = H.load_checkpoint(client, exp, arm, g, cond, seed, H.data_hash(data))
        rem = train_remote.remote(arm, seed, data['train_center'], data['train_cues'], H.N_C, H.N_Q)
        d_loss = abs(rem['history'][-1][0] - json.loads(Path(client.download_artifacts(
            client.search_runs([exp.experiment_id], f"tags.mlflow.runName = '{H.run_name(arm, g, cond, seed)}' and tags.stage = 'pindaan16'",
                               order_by=['start_time DESC'])[0].info.run_id, 'history.json')).read_text())['history'][-1][0])
        d_auc = abs(_auc50(H, arm, seed, rem['params'], data) - _auc50(H, arm, seed, local_p, data))
        d_par = max(float(np.max(np.abs(rem['params'][k] - local_p[k]))) for k in local_p)
        ok = d_loss <= EQUIV_TOL and d_auc <= EQUIV_TOL
        out = {'equivalent': ok, 'abs_diff_final_loss': d_loss, 'abs_diff_auc_bal_50': d_auc, 'max_abs_diff_params': d_par, 'tol': EQUIV_TOL,
               'remote_seconds': rem['seconds'], 'local_seconds': local_res['elapsed_seconds'], 'remote_env': rem['env']}
        mlflow.set_experiment(H.EXPERIMENT)
        with mlflow.start_run(run_name='ising-b-p16-modal-equivalence'):
            mlflow.set_tags({'stage': H.STAGE, 'device_class': 'remote_simulator', 'equivalent': str(ok), 'semcor_read': 'false'})
            mlflow.log_dict(out, 'results.json')
        print(json.dumps(out, indent=1))
    elif mode == 'all':
        eq = client.search_runs([exp.experiment_id], "tags.mlflow.runName = 'ising-b-p16-modal-equivalence'", order_by=['start_time DESC'])
        if not eq or eq[0].data.tags.get('equivalent') != 'True':
            raise SystemExit('equivalence check missing or failed: run everything locally (spec 16.5)')
        done = {r.data.tags['mlflow.runName'] for r in client.search_runs([exp.experiment_id], "tags.stage = 'pindaan16' and attributes.status = 'FINISHED'",
                                                                          max_results=1000)}
        todo = [j for j in H.jobs() if H.run_name(j[2], j[0], j[1], j[3]) not in done]
        datas = {(g, c): H.generate16(g, c) for g, c in {(j[0], j[1]) for j in todo}}
        args = [(a, s, datas[(g, c)]['train_center'], datas[(g, c)]['train_cues'], H.N_C, H.N_Q) for g, c, a, s in todo]
        print(f'{len(todo)} jobs on Modal', flush=True)
        for (g, c, a, s), res in zip(todo, train_remote.starmap(args)):
            H.log_training(a, g, c, s, res, 'remote_simulator', f"Modal CPU container (2 cores, 2 GiB), {res['env']['platform']}")
    else:
        raise SystemExit('mode must be equiv or all')
