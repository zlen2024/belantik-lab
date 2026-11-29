"""Pindaan 21 on Modal (CPU, parallel), following the P17 transport (spec P21.5: > 30 min locally -> Modal with user approval).

Only the `word_energy/` package and synthetic TRAIN arrays generated locally are sent; no PW, SemCor or holdout data.
Hash-named inputs, in-container NPZ SHA-256 manifest (written last), local verification, local MLflow logging.
  .venv/Scripts/python -m modal run scripts/modal_p21.py --mode equiv     # one loo_warm job: local vs Modal (loss and AUC within 1e-6)
  .venv/Scripts/python -m modal run scripts/modal_p21.py --mode spawn     # all jobs not yet FINISHED in MLflow
  .venv/Scripts/python scripts/modal_p21.py collect                       # verify and log every finished volume result
"""
from pathlib import Path
import hashlib, io, json, sys, time

import modal
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PINS = ['jax==0.12.0.1', 'jaxlib==0.12.0.1', 'numpy==2.5.4', 'optax==0.2.9', 'scipy==1.18.1']
EQUIV = ('loo_warm', 20261221, 'pure', 17); EQUIV_TOL = 1e-6

image = (modal.Image.debian_slim(python_version='3.13').pip_install(*PINS).env({'PYTHONPATH': '/root'})
         .add_local_dir(ROOT/'word_energy', remote_path='/root/word_energy', ignore=['**/__pycache__/**']))
app = modal.App('word-energy-p21-warm', image=image)
vol = modal.Volume.from_name('word-energy-p21-data', create_if_missing=True)


def out_name(arm, g, cond, seed, sha):
    return f'{arm}_{g}_{cond}_{seed}_{sha[:16]}'


@app.function(cpu=2.0, memory=2048, timeout=1200, retries=0, volumes={'/data': vol})
def train_to_volume(arm, g, cond, seed, sha, n_c, n_q, tag=''):
    import os, platform
    from word_energy.ising.exact_training import _imports
    from word_energy import ising_selector_b as IBm
    from word_energy.prior_schedule import optimise_sched, pi_frozen_until
    with np.load(f'/data/in/{g}_{cond}_{sha[:16]}.npz') as z:
        center, cues = z['train_center'].astype(np.int64), z['train_cues'].astype(np.int64)
    if hashlib.sha256(center.tobytes() + cues.tobytes()).hexdigest() != sha:
        raise ValueError('volume data hash mismatch')
    jax, _, optax = _imports(); started = time.monotonic()
    p, hist = optimise_sched(IBm.make_functions(), IBm.init_params(seed, n_c, n_q, 'IB2'), center, cues, seed, started, pi_frozen_until(arm))
    secs = time.monotonic() - started; params = {k: np.asarray(v) for k, v in p.items()}
    buf = io.BytesIO(); np.savez_compressed(buf, **params); blob = buf.getvalue(); name = out_name(arm, g, cond, seed, sha) + tag
    os.makedirs('/data/out', exist_ok=True)
    with open(f'/data/out/{name}.npz', 'wb') as fh:
        fh.write(blob)
    env = {'jax': jax.__version__, 'optax': optax.__version__, 'numpy': np.__version__, 'python': platform.python_version(), 'platform': platform.platform()}
    with open(f'/data/out/{name}.json', 'w') as fh:
        json.dump({'name': name, 'arm': arm, 'g': g, 'cond': cond, 'seed': seed, 'input_sha256': sha, 'npz_sha256': hashlib.sha256(blob).hexdigest(),
                   'history': hist, 'seconds': secs, 'env': env}, fh)
    vol.commit()
    return name


def _local():
    sys.path.insert(0, str(ROOT))
    from scripts import run_ising_b_warm as W, run_ising_b_purity as P
    return W, P


def _upload(P, cells):
    shas = {}
    with vol.batch_upload(force=True) as batch:
        for g, c in sorted(cells):
            d = P.generate17(g, c); ce, cu = d['train_center'].astype(np.int64), d['train_cues'].astype(np.int64)
            sha = P.train_sha(ce, cu); shas[(g, c)] = sha; buf = io.BytesIO()
            np.savez_compressed(buf, train_center=ce.astype(np.int16), train_cues=cu.astype(np.int16)); buf.seek(0)
            batch.put_file(buf, f'/in/{g}_{c}_{sha[:16]}.npz')
    return shas


def _read_verified(name, sha):
    meta = json.loads(b''.join(vol.read_file(f'/out/{name}.json')))
    if meta.get('name') != name or meta.get('input_sha256') != sha:
        raise ValueError(f'{name}: manifest/input hash mismatch')
    blob = b''.join(vol.read_file(f'/out/{name}.npz'))
    if hashlib.sha256(blob).hexdigest() != meta['npz_sha256']:
        raise ValueError(f'{name}: checkpoint hash mismatch after download')
    with np.load(io.BytesIO(blob)) as z:
        return meta, {k: z[k] for k in z.files}


def _todo(W):
    from mlflow.tracking import MlflowClient
    from word_energy.tracking import tracking_uri
    client = MlflowClient(tracking_uri()); exp = client.get_experiment_by_name(W.EXPERIMENT); done = W._done(client, exp)
    return [j for j in W.jobs() if W.run_name(*j) not in done]


def _auc50(P, params, data):
    from scripts.run_ising_b import evaluate
    from scripts.run_ising_b_shared import make_pairs, aucs
    from word_energy import ising_selector_b as IBm
    post = evaluate(IBm.make_functions(), params, data['eval_center'], data['eval_cues'])[0]; pairs = make_pairs(data)
    return float(np.mean([aucs(post, pairs, w)['bal'] for w in range(10, 20)]))


@app.local_entrypoint()
def main(mode: str = 'equiv'):
    W, P = _local()
    if mode == 'equiv':
        from word_energy import ising_selector_b as IBm
        arm, g, cond, seed = EQUIV; data = P.generate17(g, cond); sha = _upload(P, {(g, cond)})[(g, cond)]
        call = train_to_volume.spawn(arm, g, cond, seed, sha, P.N_C, P.N_Q, '_equiv')
        lp, lh = W.optimise_sched(IBm.make_functions(), IBm.init_params(seed, P.N_C, P.N_Q, 'IB2'), data['train_center'], data['train_cues'], seed,
                                  time.monotonic(), W.pi_frozen_until(arm))
        lp = {k: np.asarray(v) for k, v in lp.items()}; meta, rp = _read_verified(call.get(), sha)
        out = {'equivalent': None, 'abs_diff_final_loss': abs(meta['history'][-1][0] - lh[-1][0]),
               'abs_diff_auc_bal_50': abs(_auc50(P, rp, data) - _auc50(P, lp, data)), 'max_abs_diff_params': max(float(np.max(np.abs(rp[k] - lp[k]))) for k in lp),
               'tol': EQUIV_TOL, 'remote_env': meta['env'], 'remote_seconds': meta['seconds'], 'input_sha256': sha}
        out['equivalent'] = bool(out['abs_diff_final_loss'] <= EQUIV_TOL and out['abs_diff_auc_bal_50'] <= EQUIV_TOL)
        (ROOT/'.p21_modal_equiv.json').write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
    elif mode == 'spawn':
        if not json.loads((ROOT/'.p21_modal_equiv.json').read_text()).get('equivalent'):
            raise SystemExit('equivalence check has not passed')
        todo = _todo(W); shas = _upload(P, {(g, c) for _, g, c, _ in todo})
        res = list(train_to_volume.starmap([(a, g, c, s, shas[(g, c)], P.N_C, P.N_Q) for a, g, c, s in todo], return_exceptions=True))
        print(json.dumps({'jobs': len(todo), 'done': sum(isinstance(r, str) for r in res), 'errors': [str(r) for r in res if not isinstance(r, str)]}))
    else:
        raise SystemExit('mode must be equiv or spawn')


def collect():
    W, P = _local(); eq = json.loads((ROOT/'.p21_modal_equiv.json').read_text()); have = {e.path.split('/')[-1] for e in vol.listdir('/out')}
    n, rejected, missing = 0, [], []
    for a, g, c, s in _todo(W):
        d = P.generate17(g, c); sha = P.train_sha(d['train_center'], d['train_cues']); name = out_name(a, g, c, s, sha)
        if f'{name}.json' not in have:
            missing.append(name); continue
        try:
            meta, params = _read_verified(name, sha)
        except ValueError as e:
            rejected.append(str(e)); continue
        W.log_training(a, g, c, s, params, meta['history'], meta['seconds'], meta['env'], 'remote_simulator',
                       f"Modal CPU container (2 cores, 2 GiB), {meta['env']['platform']}",
                       {'modal_npz_sha256': meta['npz_sha256'], 'input_sha256': sha, 'modal_equivalence': str(eq['equivalent'])}); n += 1
    print(json.dumps({'logged_now': n, 'rejected': rejected, 'missing': missing}))


if __name__ == '__main__' and len(sys.argv) > 1 and sys.argv[1] == 'collect':
    collect()
