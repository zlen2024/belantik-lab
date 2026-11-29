"""Pindaan 31 / S1b (exploratory, spec frozen in commit e229819): B2-d6 (K=2, d=6) arm on the S1 V4 benchmark.
Trains B2d6 x 3 seeds on Modal (same pw4 windows and frozen loop as S1), then re-evaluates {IB2, B2, B2d6} locally with the S1 evaluator;
IB2/B2 must reproduce S1 (<= 1e-12).
  .venv/Scripts/python -m modal run scripts/modal_s1b.py
"""
from pathlib import Path
import hashlib, io, json, sys

import modal

ROOT = Path(__file__).resolve().parents[1]
PINS = ['jax==0.12.0.1', 'jaxlib==0.12.0.1', 'numpy==2.5.4', 'optax==0.2.9', 'scipy==1.18.1']
image = (modal.Image.debian_slim(python_version='3.13').pip_install(*PINS).env({'PYTHONPATH': '/root'})
         .add_local_dir(ROOT/'word_energy', remote_path='/root/word_energy', ignore=['**/__pycache__/**']))
app = modal.App('word-energy-s1b', image=image)
F_TRAIN = ROOT/'.s1_train'; K, DIM = 2, 6


def train_b2d6(seed, center, cues):
    import time, platform
    import numpy as np
    from word_energy.ising.exact_training import _imports
    from word_energy.shared_topics_training import optimise_portable
    from word_energy import sense_mixture_b as Bm
    jax, _, optax = _imports(); t0 = time.monotonic(); f, p = Bm.make_functions(), Bm.init_params(seed, 2000, 2000, K, DIM)
    p, hist = optimise_portable(f, p, np.asarray(center, np.int64), np.asarray(cues, np.int64), seed, t0, time_limit=1800)
    return {'params': {k: np.asarray(v) for k, v in p.items()}, 'history': hist, 'seconds': time.monotonic() - t0, 'env': {'jax': jax.__version__, 'platform': platform.platform()}}


@app.function(cpu=2.0, memory=4096, timeout=3600, retries=0)
def remote_train(seed, center, cues):
    return train_b2d6(seed, center, cues)


@app.local_entrypoint()
def main():
    sys.path.insert(0, str(ROOT))
    import numpy as np, mlflow
    from scripts.modal_s1 import _load_fixture
    from scripts import run_s1 as S
    from word_energy import ising_selector_b as IBm, sense_mixture_b as Bm
    from word_energy.tracking import RunContract, log_contract, tracking_uri
    c, fix_run, info, D = _load_fixture(); ce, cu = D['pw4_center'].astype(np.int16), D['pw4_cues'].astype(np.int16)
    res = list(remote_train.starmap([(s, ce, cu) for s in S.SEEDS], return_exceptions=True))
    man = json.loads((F_TRAIN/'manifest.json').read_text())
    for s, r in zip(S.SEEDS, res):
        if not isinstance(r, dict):
            raise SystemExit(f'training failed {s}: {r}')
        buf = io.BytesIO(); np.savez_compressed(buf, **r['params']); blob = buf.getvalue(); (F_TRAIN/f'B2d6_{s}.npz').write_bytes(blob)
        man[f'B2d6:{s}'] = {'sha256': hashlib.sha256(blob).hexdigest(), 'seconds': r['seconds'], 'loss_first_last': [r['history'][0][0], r['history'][-1][0]], 'env': r['env']}
    (F_TRAIN/'manifest_s1b.json').write_text(json.dumps(man, indent=1))
    M = {}
    for a in ('IB2', 'B2', 'B2d6'):
        f = IBm.make_functions() if a == 'IB2' else Bm.make_functions()
        for s in S.SEEDS:
            blob = (F_TRAIN/f'{a}_{s}.npz').read_bytes()
            if hashlib.sha256(blob).hexdigest() != man[f'{a}:{s}']['sha256']:
                raise ValueError('checkpoint hash mismatch')
            with np.load(io.BytesIO(blob)) as z:
                M[(a, s)] = (f, f'{a}:{s}', {k: z[k] for k in z.files})
    wt = [(p['a'], 'random', p['tertile'], p['a_word'] + '/' + p['b_word']) for p in info['pairs']] + [(x['a'], 'control', 'p=0.5', x['word']) for x in info['controls']]
    pooled = [(t, k, ('50:50' if k == 'random' else s), l) for t, k, s, l in wt]
    per, summ = S.evaluate_targets(M, ('IB2', 'B2', 'B2d6'), D, pooled)
    s1 = json.loads(Path(c.download_artifacts('5b9230d902e244428a81889ff90ae045', 'results.json')).read_text())
    old = {r['target']: r for r in s1['per_target'] if r['included']}; mism = []
    for r in per:
        if r['included']:
            for a in ('IB2', 'B2'):
                if abs(r[f'auc_{a}_bal'] - old[r['target']][f'auc_{a}_bal']) > 1e-12:
                    mism.append((r['target'], a))
    tert = {l: s for _, k, s, l in wt}; rows = [dict(r, tertile=tert[r['target']]) for r in per if r['included'] and r['kind'] == 'random']
    def delta(rs, a, b):
        return S.paired_delta(rs, a, b) if rs else (None, None)
    out = {'identity_with_s1_mismatches': mism, 'n': len(rows)}
    for t in ('mudah', 'sederhana', 'sukar', 'all'):
        rs = rows if t == 'all' else [r for r in rows if r['tertile'] == t]
        out[t] = {'n': len(rs), 'B2d6_minus_IB2': delta(rs, 'B2d6', 'IB2'), 'B2_minus_B2d6': delta(rs, 'B2', 'B2d6'),
                  'macro': {a: float(np.mean([r[f'auc_{a}_bal'] for r in rs])) for a in ('IB2', 'B2', 'B2d6')}}
    m, ci = out['mudah']['B2d6_minus_IB2']
    out['reading'] = 'invalid_identity' if mism else ('h_cap_supported' if abs(m) <= .02 else 'h_cap_rejected' if (m >= .03 and ci[0] > 0) else 'h_cap_inconclusive')
    g = summ.get('random:50:50'); out['primary_B2d6'] = S.primary(g, 'B2d6') if g else None
    out['n_params'] = {a: int(sum(np.asarray(v).size for v in M[(a, 17)][2].values())) for a in ('IB2', 'B2', 'B2d6')}
    mlflow.set_tracking_uri(tracking_uri()); mlflow.set_experiment('word-energy-sense-mechanism-gate')
    with mlflow.start_run(run_name='s1b-b2d6') as run:
        mlflow.set_tags({'stage': 'pindaan31-s1b', 'execution_tier': 'classical', 'device_class': 'remote_simulator', 'exploratory': 'true', 'reading': out['reading'], 'semcor_read': 'false'})
        log_contract(mlflow, RunContract('classical', 'remote_simulator', 'S1b: B2-d6 capacity arm on S1 V4 benchmark (exploratory)', '1 - TV posterior similarity', 'mixture z', 'n/a',
                     'exact; Adam .01 clip 5 6000 updates', 20261130, fix_run, 'V4 pw4 trained / PW-EVAL scored (targets already seen in S1)', 'no graph', 'exploratory'), {'reading': out['reading']})
        mlflow.log_dict({'summary': out, 'per_target': per, 'eval_summary': summ}, 'results.json'); mlflow.log_artifact(str(Path(__file__)), 'source_snapshot')
        print('RUN', run.info.run_id)
    print(json.dumps(out, indent=1, default=str))
