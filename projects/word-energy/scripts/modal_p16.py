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


vol = modal.Volume.from_name('word-energy-p16-data', create_if_missing=True)


@app.function(cpu=2.0, memory=2048, timeout=1200, retries=0)
def train_remote(arm, seed, center, cues, n_c, n_q):
    from word_energy.shared_topics_training import train_core
    return train_core(arm, seed, center, cues, n_c, n_q)


@app.function(cpu=2.0, memory=2048, timeout=1200, retries=0, volumes={'/data': vol})
def train_remote_key(g, cond, arm, seed, sha, n_c, n_q):
    """Same training core; TRAIN arrays read once from the volume (uploaded by the local entrypoint) and hash-checked."""
    import hashlib
    from word_energy.shared_topics_training import train_core
    with np.load(f'/data/{g}_{cond}.npz') as z:
        center, cues = z['train_center'].astype(np.int64), z['train_cues'].astype(np.int64)
    if hashlib.sha256(center.tobytes() + cues.tobytes()).hexdigest() != sha:
        raise ValueError('volume data hash mismatch')
    return (g, cond, arm, seed), train_core(arm, seed, center, cues, n_c, n_q)


@app.function(cpu=2.0, memory=2048, timeout=1200, retries=0, volumes={'/data': vol})
def train_to_volume(g, cond, arm, seed, sha, n_c, n_q):
    """Detached variant: writes params (npz) and history/cost/env (json) to the volume, so a dropped client loses nothing."""
    import io, os
    (key, res) = train_remote_key.local(g, cond, arm, seed, sha, n_c, n_q)
    os.makedirs('/data/out', exist_ok=True); name = f'{arm}_{g}_{cond}_{seed}'
    np.savez_compressed(f'/data/out/{name}.npz', **res['params'])
    with open(f'/data/out/{name}.json', 'w') as fh:
        json.dump({k: res[k] for k in ('history', 'seconds', 'peak_rss_bytes', 'env')}, fh)
    vol.commit()
    return name


def _upload(H, todo):
    import hashlib, io
    shas = {}
    with vol.batch_upload(force=True) as batch:
        for g, c in sorted({(j[0], j[1]) for j in todo}):
            d = H.generate16(g, c); ce, cu = d['train_center'].astype(np.int64), d['train_cues'].astype(np.int64)
            shas[(g, c)] = hashlib.sha256(ce.tobytes() + cu.tobytes()).hexdigest(); buf = io.BytesIO()
            np.savez_compressed(buf, train_center=ce.astype(np.int16), train_cues=cu.astype(np.int16)); buf.seek(0)
            batch.put_file(buf, f'/{g}_{c}.npz')
    return shas


def collect():
    """Plain local process (no app): log every finished volume result not yet in MLflow."""
    import io
    H = _local()
    from mlflow.tracking import MlflowClient
    from word_energy.tracking import tracking_uri
    client = MlflowClient(tracking_uri()); exp = client.get_experiment_by_name(H.EXPERIMENT)
    done = {r.data.tags['mlflow.runName'] for r in client.search_runs([exp.experiment_id], "tags.stage = 'pindaan16' and attributes.status = 'FINISHED'",
                                                                      max_results=1000)}
    have = {e.path.split('/')[-1] for e in vol.listdir('/out')}; n = 0
    for g, c, a, s in H.jobs():
        name = f'{a}_{g}_{c}_{s}'
        if H.run_name(a, g, c, s) in done or f'{name}.json' not in have or f'{name}.npz' not in have:
            continue
        meta = json.loads(b''.join(vol.read_file(f'/out/{name}.json')))
        with np.load(io.BytesIO(b''.join(vol.read_file(f'/out/{name}.npz')))) as z:
            params = {k: z[k] for k in z.files}
        H.log_training(a, g, c, s, dict(meta, params=params), 'remote_simulator', f"Modal CPU container (2 cores, 2 GiB), {meta['env']['platform']}"); n += 1
    missing = [H.run_name(a, g, c, s) for g, c, a, s in H.jobs() if H.run_name(a, g, c, s) not in done]
    print(json.dumps({'logged_now': n, 'not_in_mlflow_before': len(missing)}))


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
        import hashlib, io
        shas = {}
        with vol.batch_upload(force=True) as batch:
            for g, c in sorted({(j[0], j[1]) for j in todo}):
                d = H.generate16(g, c); ce, cu = d['train_center'].astype(np.int64), d['train_cues'].astype(np.int64)
                shas[(g, c)] = hashlib.sha256(ce.tobytes() + cu.tobytes()).hexdigest(); buf = io.BytesIO()
                np.savez_compressed(buf, train_center=ce.astype(np.int16), train_cues=cu.astype(np.int16)); buf.seek(0)
                batch.put_file(buf, f'/{g}_{c}.npz')
        print(f'uploaded {len(shas)} datasets; {len(todo)} jobs on Modal', flush=True)
        args = [(g, c, a, s, shas[(g, c)], H.N_C, H.N_Q) for g, c, a, s in todo]; failed = []
        for out in train_remote_key.starmap(args, order_outputs=False, return_exceptions=True):
            if isinstance(out, BaseException):
                failed.append(repr(out)); print('FAILED', repr(out), flush=True); continue
            (g, c, a, s), res = out
            H.log_training(a, g, c, s, res, 'remote_simulator', f"Modal CPU container (2 cores, 2 GiB), {res['env']['platform']}")
        print(json.dumps({'failed': failed}), flush=True)
    elif mode == 'spawn':
        eq = client.search_runs([exp.experiment_id], "tags.mlflow.runName = 'ising-b-p16-modal-equivalence'", order_by=['start_time DESC'])
        if not eq or eq[0].data.tags.get('equivalent') != 'True':
            raise SystemExit('equivalence check missing or failed')
        done = {r.data.tags['mlflow.runName'] for r in client.search_runs([exp.experiment_id], "tags.stage = 'pindaan16' and attributes.status = 'FINISHED'",
                                                                          max_results=1000)}
        todo = [j for j in H.jobs() if H.run_name(j[2], j[0], j[1], j[3]) not in done]; shas = _upload(H, todo)
        calls = [train_to_volume.spawn(g, c, a, s, shas[(g, c)], H.N_C, H.N_Q) for g, c, a, s in todo]
        print(f'spawned {len(calls)} detached jobs', flush=True)
    else:
        raise SystemExit('mode must be equiv, all or spawn')


if __name__ == '__main__' and len(sys.argv) > 1 and sys.argv[1] == 'collect':
    collect()
