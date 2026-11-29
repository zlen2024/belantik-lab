"""Pindaan 17 on Modal (CPU, parallel). Spec §17.5: pinned P16 image, new P17 volume, hash-named inputs/outputs,
in-container checkpoint SHA-256 manifest, equivalence through the same Volume path before measurement, local MLflow.

Only the `word_energy/` source package and synthetic TRAIN arrays generated locally are sent; no PW, SemCor or holdout data.
Run from the project root with the project venv:
  .venv/Scripts/python scripts/run_ising_b_purity.py train-local 20261211 mixed IB2 17   # local half of the equivalence check
  .venv/Scripts/python -m modal run scripts/modal_p17.py --mode equiv
  .venv/Scripts/python -m modal run --detach scripts/modal_p17.py --mode spawn
  .venv/Scripts/python scripts/modal_p17.py collect
"""
from pathlib import Path
import hashlib, io, json, sys

import modal
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PINS = ['jax==0.12.0.1', 'jaxlib==0.12.0.1', 'numpy==2.5.4', 'optax==0.2.9', 'scipy==1.18.1']
EQUIV_TOL = 1e-6

image = (modal.Image.debian_slim(python_version='3.13').pip_install(*PINS).env({'PYTHONPATH': '/root'})
         .add_local_dir(ROOT/'word_energy', remote_path='/root/word_energy', ignore=['**/__pycache__/**']))
app = modal.App('word-energy-p17-purity', image=image)
vol = modal.Volume.from_name('word-energy-p17-data', create_if_missing=True)


def out_name(arm, g, cond, seed, sha):
    return f'{arm}_{g}_{cond}_{seed}_{sha[:16]}'


@app.function(cpu=2.0, memory=2048, timeout=1200, retries=0, volumes={'/data': vol})
def train_to_volume(g, cond, arm, seed, sha, n_c, n_q):
    """Read hash-named TRAIN arrays, verify hash, train, write NPZ then a JSON manifest (written last) with the NPZ SHA-256 computed here."""
    import os
    from word_energy.shared_topics_training import train_core
    with np.load(f'/data/in/{g}_{cond}_{sha[:16]}.npz') as z:
        center, cues = z['train_center'].astype(np.int64), z['train_cues'].astype(np.int64)
    if hashlib.sha256(center.tobytes() + cues.tobytes()).hexdigest() != sha:
        raise ValueError('volume data hash mismatch')
    res = train_core(arm, seed, center, cues, n_c, n_q)
    buf = io.BytesIO(); np.savez_compressed(buf, **res['params']); blob = buf.getvalue()
    os.makedirs('/data/out', exist_ok=True); name = out_name(arm, g, cond, seed, sha)
    with open(f'/data/out/{name}.npz', 'wb') as fh:
        fh.write(blob)
    manifest = {'name': name, 'arm': arm, 'g': g, 'cond': cond, 'seed': seed, 'input_sha256': sha, 'npz_sha256': hashlib.sha256(blob).hexdigest(),
                'history': res['history'], 'seconds': res['seconds'], 'peak_rss_bytes': res['peak_rss_bytes'], 'env': res['env']}
    with open(f'/data/out/{name}.json', 'w') as fh:
        json.dump(manifest, fh)
    vol.commit()
    return name


def _local():
    sys.path.insert(0, str(ROOT))
    from scripts import run_ising_b_purity as P
    return P


def _upload(P, todo):
    shas = {}
    with vol.batch_upload(force=True) as batch:
        for g, c in sorted({(j[0], j[1]) for j in todo}):
            d = P.generate17(g, c); ce, cu = d['train_center'].astype(np.int64), d['train_cues'].astype(np.int64)
            sha = P.train_sha(ce, cu); shas[(g, c)] = sha; buf = io.BytesIO()
            np.savez_compressed(buf, train_center=ce.astype(np.int16), train_cues=cu.astype(np.int16)); buf.seek(0)
            batch.put_file(buf, f'/in/{g}_{c}_{sha[:16]}.npz')
    return shas


def _read_verified(P, name, expected_input_sha):
    """Download manifest + NPZ, reject on missing manifest, wrong input hash or NPZ hash mismatch."""
    meta = json.loads(b''.join(vol.read_file(f'/out/{name}.json')))
    if meta.get('name') != name or meta.get('input_sha256') != expected_input_sha:
        raise ValueError(f'{name}: manifest/input hash mismatch')
    blob = b''.join(vol.read_file(f'/out/{name}.npz'))
    if hashlib.sha256(blob).hexdigest() != meta['npz_sha256']:
        raise ValueError(f'{name}: checkpoint hash mismatch after download')
    with np.load(io.BytesIO(blob)) as z:
        params = {k: z[k] for k in z.files}
    return meta, params


def _done(client, exp):
    return {r.data.tags['mlflow.runName'] for r in client.search_runs([exp.experiment_id], "tags.stage = 'pindaan17' and attributes.status = 'FINISHED'",
                                                                      max_results=1000)}


def _equiv_ok(client, exp):
    eq = client.search_runs([exp.experiment_id], "tags.mlflow.runName = 'ising-b-p17-modal-equivalence'", order_by=['start_time DESC'])
    return bool(eq) and eq[0].data.tags.get('equivalent') == 'True'


def collect():
    """Plain local process: log every verified volume result not yet in MLflow."""
    P = _local()
    from mlflow.tracking import MlflowClient
    from word_energy.tracking import tracking_uri
    client = MlflowClient(tracking_uri()); exp = client.get_experiment_by_name(P.EXPERIMENT); done = _done(client, exp)
    have = {e.path.split('/')[-1] for e in vol.listdir('/out')}; n = 0; rejected = []; shas = {}
    for g, c, a, s in P.jobs():
        if P.run_name(a, g, c, s) in done:
            continue
        if (g, c) not in shas:
            d = P.generate17(g, c); shas[(g, c)] = P.train_sha(d['train_center'], d['train_cues'])
        name = out_name(a, g, c, s, shas[(g, c)])
        if f'{name}.json' not in have or f'{name}.npz' not in have:
            continue
        try:
            meta, params = _read_verified(P, name, shas[(g, c)])
        except ValueError as e:
            rejected.append(str(e)); continue
        P.log_training(a, g, c, s, dict(meta, params=params), 'remote_simulator', f"Modal CPU container (2 cores, 2 GiB), {meta['env']['platform']}",
                       {'modal_npz_sha256': meta['npz_sha256'], 'input_sha256': meta['input_sha256']}); n += 1
    done = _done(client, exp)
    print(json.dumps({'logged_now': n, 'rejected': rejected, 'still_missing': [P.run_name(a, g, c, s) for g, c, a, s in P.jobs() if P.run_name(a, g, c, s) not in done]}))


def _auc50(P, arm, seed, params, data):
    from scripts.run_ising_b import evaluate
    from scripts.run_ising_b_shared import make_pairs, aucs
    from word_energy.shared_topics_training import model
    post = evaluate(model(arm, seed, P.N_C, P.N_Q)[0], params, data['eval_center'], data['eval_cues'])[0]; pairs = make_pairs(data)
    return float(np.mean([aucs(post, pairs, w)['bal'] for w in pairs if data['group'][w] == 1]))


@app.local_entrypoint()
def main(mode: str = 'equiv'):
    P = _local()
    import mlflow
    from mlflow.tracking import MlflowClient
    from word_energy.tracking import tracking_uri
    mlflow.set_tracking_uri(tracking_uri()); client = MlflowClient(); exp = client.get_experiment_by_name(P.EXPERIMENT)
    if mode == 'equiv':
        g, cond, arm, seed = P.EQUIV; data = P.generate17(g, cond)
        run, local_res, local_p = P.load_checkpoint(client, exp, arm, g, cond, seed, P.data_hash(data))
        sha = _upload(P, [P.EQUIV])[(g, cond)]
        name = train_to_volume.remote(g, cond, arm, seed, sha, P.N_C, P.N_Q)
        meta, rem_p = _read_verified(P, name, sha)
        local_hist = json.loads(Path(client.download_artifacts(run.info.run_id, 'history.json')).read_text())['history']
        d_loss = abs(meta['history'][-1][0] - local_hist[-1][0])
        d_auc = abs(_auc50(P, arm, seed, rem_p, data) - _auc50(P, arm, seed, local_p, data))
        d_par = max(float(np.max(np.abs(rem_p[k] - local_p[k]))) for k in local_p)
        ok = d_loss <= EQUIV_TOL and d_auc <= EQUIV_TOL
        out = {'equivalent': ok, 'path': 'volume (same as measurement runs)', 'abs_diff_final_loss': d_loss, 'abs_diff_auc_bal_50': d_auc,
               'max_abs_diff_params': d_par, 'tol': EQUIV_TOL, 'remote_seconds': meta['seconds'], 'local_seconds': local_res['elapsed_seconds'],
               'remote_env': meta['env'], 'modal_npz_sha256': meta['npz_sha256'], 'input_sha256': sha}
        mlflow.set_experiment(P.EXPERIMENT)
        with mlflow.start_run(run_name='ising-b-p17-modal-equivalence'):
            mlflow.set_tags({'stage': P.STAGE, 'device_class': 'remote_simulator', 'equivalent': str(ok), 'semcor_read': 'false'})
            mlflow.log_dict(out, 'results.json')
        print(json.dumps(out, indent=1))
    elif mode == 'spawn':
        if not _equiv_ok(client, exp):
            raise SystemExit('equivalence check missing or failed: run everything locally (spec 17.5)')
        done = _done(client, exp); todo = [j for j in P.jobs() if P.run_name(j[2], j[0], j[1], j[3]) not in done]; shas = _upload(P, todo)
        calls = [train_to_volume.spawn(g, c, a, s, shas[(g, c)], P.N_C, P.N_Q) for g, c, a, s in todo]
        print(f'spawned {len(calls)} detached jobs', flush=True)
    else:
        raise SystemExit('mode must be equiv or spawn')


if __name__ == '__main__' and len(sys.argv) > 1 and sys.argv[1] == 'collect':
    collect()
