"""D19b pw3b on Modal (CPU, one container per target). Spec: commit 49c971a (§D19b.7: > 30 min locally -> Modal with user approval).

Only the five PW-TRAIN `train_*` arrays (hash-checked locally against the V3b fixture) and the D19b source are sent;
no PW-EVAL, SemCor or holdout data. Each container recomputes the same per-split candidate matrices, runs
`target_row` for one target (seeds keyed by target id, so parallelism cannot change results), and writes a JSON row
plus a manifest (input SHA-256, row SHA-256) to a new Volume. Results are verified and logged to local MLflow by `collect`.

Run from the project root with the project venv:
  .venv/Scripts/python -m modal run scripts/modal_d19b.py --mode equiv     # one target: local vs Modal must agree (tol 1e-9)
  .venv/Scripts/python -m modal run scripts/modal_d19b.py --mode spawn     # all 54 targets
  .venv/Scripts/python scripts/modal_d19b.py collect                       # verify, apply gates, log `d19b-pw3b`
"""
from pathlib import Path
import hashlib, io, json, sys

import modal
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PINS = ['numpy==2.5.4', 'scipy==1.18.1', 'mlflow==3.18.0']
KEYS = ('center', 'cues', 'target', 'origin', 'doc'); V = 2000; TOL = 1e-9; EQUIV_ID = None   # first target of the frozen list

image = (modal.Image.debian_slim(python_version='3.13').pip_install(*PINS).env({'PYTHONPATH': '/root'})
         .add_local_dir(ROOT/'word_energy', remote_path='/root/word_energy', ignore=['**/__pycache__/**'])
         .add_local_file(ROOT/'scripts/measure_anchor_contrast.py', '/root/scripts/measure_anchor_contrast.py')
         .add_local_file(ROOT/'scripts/measure_anchor_contrast3.py', '/root/scripts/measure_anchor_contrast3.py'))
app = modal.App('word-energy-d19b', image=image)
vol = modal.Volume.from_name('word-energy-d19b-data', create_if_missing=True)


def arrays_sha(arrs):
    h = hashlib.sha256()
    for a in arrs:
        h.update(str(a.dtype).encode() + str(a.shape).encode() + np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


@app.function(cpu=1.0, memory=4096, timeout=1800, retries=0, volumes={'/data': vol})
def compute_target(sha, targets, idx):
    import os
    from scripts import measure_anchor_contrast3 as M3
    with np.load(f'/data/in/train_{sha[:16]}.npz') as z:
        arrs = [z[k] for k in KEYS]
    if arrays_sha(arrs) != sha:
        raise ValueError('volume data hash mismatch')
    tc, tq, tt, to, td = arrs
    splits, Mt, cand = M3.prepare(tc, tq, td, [t[0] for t in targets], V, V)
    row = M3.target_row(Mt, cand, splits, V, tc, tq, tt, to, td, *targets[idx])
    blob = json.dumps(row, sort_keys=True).encode(); name = f'row_{idx:02d}_{row["id"]}_{sha[:16]}'
    os.makedirs('/data/out', exist_ok=True)
    with open(f'/data/out/{name}.json', 'wb') as fh:
        fh.write(blob)
    with open(f'/data/out/{name}.manifest.json', 'w') as fh:
        json.dump({'name': name, 'input_sha256': sha, 'row_sha256': hashlib.sha256(blob).hexdigest(), 'idx': idx}, fh)
    vol.commit()
    return name


def _local():
    sys.path.insert(0, str(ROOT))
    from mlflow.tracking import MlflowClient
    from word_energy.tracking import tracking_uri
    from scripts import measure_anchor_contrast3 as M3
    client = MlflowClient(tracking_uri()); arrs, targets = M3.load_train(client)
    return M3, client, arrs, [list(t) for t in targets]


def _upload(arrs):
    sha = arrays_sha(arrs); buf = io.BytesIO(); np.savez_compressed(buf, **dict(zip(KEYS, arrs))); buf.seek(0)
    with vol.batch_upload(force=True) as b:
        b.put_file(buf, f'/in/train_{sha[:16]}.npz')
    return sha


def _read_verified(name, sha):
    meta = json.loads(b''.join(vol.read_file(f'/out/{name}.manifest.json')))
    blob = b''.join(vol.read_file(f'/out/{name}.json'))
    if meta['input_sha256'] != sha or hashlib.sha256(blob).hexdigest() != meta['row_sha256']:
        raise ValueError(f'{name}: hash mismatch')
    return json.loads(blob)


def _close(a, b, path=''):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_close(a[k], b[k], f'{path}.{k}') for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(_close(x, y, path) for x, y in zip(a, b))
    if isinstance(a, float) and isinstance(b, (int, float)):
        return abs(a - b) <= TOL
    return a == b


@app.local_entrypoint()
def main(mode: str = 'equiv'):
    M3, client, arrs, targets = _local(); sha = _upload(arrs)
    if mode == 'equiv':
        tc, tq, tt, to, td = arrs; splits, Mt, cand = M3.prepare(tc, tq, td, [t[0] for t in targets], V, V)
        local = json.loads(json.dumps(M3.target_row(Mt, cand, splits, V, tc, tq, tt, to, td, *targets[0]), sort_keys=True))
        remote = _read_verified(compute_target.remote(sha, targets, 0), sha)
        ok = _close(local, remote); print(json.dumps({'equivalent': ok, 'target': targets[0][3], 'input_sha256': sha}))
        Path(ROOT/'.d19b_modal_equiv.json').write_text(json.dumps({'equivalent': ok, 'input_sha256': sha, 'target': targets[0][3]}))
    elif mode == 'spawn':
        if not json.loads((ROOT/'.d19b_modal_equiv.json').read_text()).get('equivalent'):
            raise SystemExit('equivalence check has not passed')
        names = list(compute_target.map([sha]*len(targets), [targets]*len(targets), range(len(targets)), return_exceptions=True))
        print(json.dumps({'done': sum(isinstance(n, str) for n in names), 'errors': [str(n) for n in names if not isinstance(n, str)]}))


def collect():
    M3, client, arrs, targets = _local(); sha = arrays_sha(arrs)
    have = {e.path.split('/')[-1] for e in vol.listdir('/out')}; rows = []
    for idx, t in enumerate(targets):
        name = f'row_{idx:02d}_{t[0]}_{sha[:16]}'
        if f'{name}.manifest.json' not in have:
            raise SystemExit(f'missing {name}')
        rows.append(_read_verified(name, sha))
    eq = json.loads((ROOT/'.d19b_modal_equiv.json').read_text())
    M3.summarise(rows, M3.synthetic_result(client), client,
                 {'device_class': 'remote_simulator', 'backend': 'Modal CPU containers (1 core, 4 GiB), one per target', 'input_sha256': sha,
                  'modal_equivalence': str(eq['equivalent'])})


if __name__ == '__main__' and len(sys.argv) > 1 and sys.argv[1] == 'collect':
    collect()
