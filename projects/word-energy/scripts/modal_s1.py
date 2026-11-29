"""S1 training on Modal CPU (9 jobs: IB2/B2/B1w x seeds 17/29/43 on the pw4 200k windows), then local decision.
  .venv/Scripts/python -m modal run scripts/modal_s1.py
Requires `run_s1.py build` (s1-v4-fixture) and `run_s1.py identity` (identical) to have passed.
"""
from pathlib import Path
import hashlib, io, json, sys

import modal

ROOT = Path(__file__).resolve().parents[1]
PINS = ['jax==0.12.0.1', 'jaxlib==0.12.0.1', 'numpy==2.5.4', 'optax==0.2.9', 'scipy==1.18.1']
image = (modal.Image.debian_slim(python_version='3.13').pip_install(*PINS).env({'PYTHONPATH': '/root'})
         .add_local_dir(ROOT/'word_energy', remote_path='/root/word_energy', ignore=['**/__pycache__/**']))
app = modal.App('word-energy-s1', image=image)
F_EQ, F_TRAIN = ROOT/'.s1_modal_equiv.json', ROOT/'.s1_train'


def train_core(arm, seed, center, cues):
    import time, platform
    import numpy as np
    from word_energy.ising.exact_training import _imports
    from word_energy.shared_topics_training import optimise_portable
    from word_energy import ising_selector_b as IBm, sense_mixture_b as Bm
    jax, _, optax = _imports(); t0 = time.monotonic()
    if arm == 'IB2':
        f, p = IBm.make_functions(), IBm.init_params(seed, 2000, 2000, 'IB2')
    else:
        K, d = Bm.ARMS_B[arm]; f, p = Bm.make_functions(), Bm.init_params(seed, 2000, 2000, K, d)
    p, hist = optimise_portable(f, p, np.asarray(center, np.int64), np.asarray(cues, np.int64), seed, t0, time_limit=1800)
    return {'params': {k: np.asarray(v) for k, v in p.items()}, 'history': hist, 'seconds': time.monotonic() - t0,
            'env': {'jax': jax.__version__, 'optax': optax.__version__, 'numpy': np.__version__, 'platform': platform.platform()}}


@app.function(cpu=2.0, memory=4096, timeout=3600, retries=0)
def remote_train(arm, seed, center, cues):
    return train_core(arm, seed, center, cues)


def _load_fixture():
    sys.path.insert(0, str(ROOT))
    import numpy as np
    from mlflow.tracking import MlflowClient
    from word_energy.tracking import tracking_uri
    from word_energy.text8_development import sha_array
    c = MlflowClient(tracking_uri()); e = c.get_experiment_by_name('word-energy-sense-mechanism-gate')
    run = c.search_runs([e.experiment_id], "tags.mlflow.runName = 's1-v4-fixture' and attributes.status = 'FINISHED'", order_by=['start_time DESC'])[0]
    info = json.loads(Path(c.download_artifacts(run.info.run_id, 'fixture.json')).read_text())
    with np.load(c.download_artifacts(run.info.run_id, 'dataset/v4_windows.npz')) as z:
        D = {k: z[k] for k in z.files if k.startswith(('pw4_', 'eval_'))}
    for k, a in D.items():
        if sha_array(a) != info['hashes'][k]:
            raise ValueError(f'{k} hash mismatch')
    return c, run.info.run_id, info, D


@app.local_entrypoint()
def main():
    import numpy as np
    if not json.loads((ROOT/'.s1_identity.json').read_text())['identical']:
        raise SystemExit('evaluator identity check failed')
    c, fix_run, info, D = _load_fixture()
    if not (info['checks']['V1_oracle_and_blind'] and info['checks']['V2_controls_contain_half'] and info['checks']['eligible_ok']):
        print('fixture checks failed -> benchmark_invalid'); return decide(c, fix_run, info, D, {}, False)
    ce, cu = D['pw4_center'].astype(np.int16), D['pw4_cues'].astype(np.int16)
    loc = train_core('B2', 17, ce, cu); rem = remote_train.remote('B2', 17, ce, cu)
    dl = abs(loc['history'][-1][0] - rem['history'][-1][0]); dp = max(float(np.max(np.abs(loc['params'][k] - rem['params'][k]))) for k in loc['params'])
    eq = {'abs_diff_final_loss': dl, 'max_abs_diff_params': dp, 'equivalent': dl <= 1e-6, 'remote_platform': rem['env']['platform']}
    F_EQ.write_text(json.dumps(eq, indent=1)); print(json.dumps(eq), flush=True)
    if not eq['equivalent']:
        raise SystemExit('equivalence failed')
    jobs = [(a, s) for a in ('IB2', 'B2', 'B1w') for s in (17, 29, 43)]
    res = list(remote_train.starmap([(a, s, ce, cu) for a, s in jobs], return_exceptions=True))
    F_TRAIN.mkdir(exist_ok=True); out = {}
    for (a, s), r in zip(jobs, res):
        if not isinstance(r, dict):
            raise SystemExit(f'training failed {a} {s}: {r}')
        buf = io.BytesIO(); np.savez_compressed(buf, **r['params']); blob = buf.getvalue(); (F_TRAIN/f'{a}_{s}.npz').write_bytes(blob)
        out[f'{a}:{s}'] = {'sha256': hashlib.sha256(blob).hexdigest(), 'seconds': r['seconds'], 'loss_first_last': [r['history'][0][0], r['history'][-1][0]], 'env': r['env']}
    (F_TRAIN/'manifest.json').write_text(json.dumps(out, indent=1)); decide(c, fix_run, info, D, out, True)


def decide(c, fix_run, info, D, manifest, valid):
    import numpy as np, mlflow
    from scripts import run_s1 as S
    from word_energy import ising_selector_b as IBm, sense_mixture_b as Bm
    from word_energy.tracking import RunContract, log_contract, tracking_uri
    words_targets = [(p['a'], 'random', p['tertile'], p['a_word'] + '/' + p['b_word']) for p in info['pairs']] + [(x['a'], 'control', 'p=0.5', x['word']) for x in info['controls']]
    result = {'fixture_run': fix_run, 'checks': info['checks'], 'selection': info['selection'], 'manifest': manifest}
    if valid:
        M = {}
        for a in ('IB2', 'B2', 'B1w'):
            f = IBm.make_functions() if a == 'IB2' else Bm.make_functions()
            for s in S.SEEDS:
                blob = (F_TRAIN/f'{a}_{s}.npz').read_bytes()
                if hashlib.sha256(blob).hexdigest() != manifest[f'{a}:{s}']['sha256']:
                    raise ValueError('checkpoint hash mismatch')
                with np.load(io.BytesIO(blob)) as z:
                    M[(a, s)] = (f, f'{a}:{s}', {k: z[k] for k in z.files})
        # tertile labels are the "stratum"; the primary group is all random 50:50 targets pooled
        pooled_targets = [(t, k, ('50:50' if k == 'random' else s), l) for t, k, s, l in words_targets]
        per_p, summ_p = S.evaluate_targets(M, ('IB2', 'B2', 'B1w'), D, pooled_targets)
        tert_of = {l: s for _, k, s, l in words_targets}; per = [dict(r, stratum=tert_of[r['target']]) for r in per_p]; summ = None
        g = summ_p.get('random:50:50'); rows = [r for r in per_p if r['included'] and r['kind'] == 'random']
        pib, pb2 = (S.primary(g, 'IB2'), S.primary(g, 'B2')) if g else ({'pass': False}, {'pass': False})
        mean, ci = S.paired_delta(rows) if rows else (float('nan'), [float('nan')]*2)
        verdict = S.decide_rule(True, len(rows), pib, pb2, mean, ci)
        tert = {t: S.paired_delta([r for r in per if r['included'] and r['kind'] == 'random' and r['stratum'] == t]) for t in ('sukar', 'sederhana', 'mudah')
                if any(r['included'] and r['stratum'] == t for r in per)}
        from scipy.stats import spearmanr
        rho = {f'{a}|{b}': float(spearmanr([r[f'auc_{a}_bal'] for r in rows], [r[f'auc_{b}_bal'] for r in rows])[0]) for a, b in (('IB2', 'B2'), ('IB2', 'B1w'), ('B2', 'B1w'))}
        result.update(verdict=verdict, delta_IB2_minus_B2={'mean': mean, 'ci95': ci, 'n': len(rows)}, primary={'IB2': pib, 'B2': pb2},
                      delta_by_tertile={t: {'mean': m, 'ci95': c_} for t, (m, c_) in tert.items()}, spearman=rho, summary_pooled=summ_p, summary_by_tertile=summ, per_target=per_p)
    else:
        result['verdict'] = 'benchmark_invalid'
    mlflow.set_tracking_uri(tracking_uri()); mlflow.set_experiment('word-energy-sense-mechanism-gate')
    with mlflow.start_run(run_name='s1-decision') as run:
        mlflow.set_tags({'stage': 'pindaan30-s1', 'execution_tier': 'classical', 'device_class': 'remote_simulator', 'verdict': result['verdict'], 'semcor_read': 'false', 'training': 'modal'})
        log_contract(mlflow, RunContract('classical', 'remote_simulator', 'S1 V4 paired semantic benchmark: IB2 vs B2 (B1w control)', '1 - TV selector posterior similarity',
                     'selector h / mixture z; origin labels {0,1}', 'beta=1 absorbed', 'exact enumeration; Adam .01 clip 5 6000 updates batch 128', 20261130, fix_run,
                     'V4 pw4 200k PW-TRAIN trained / PW-EVAL scored once; holdout and SemCor untouched', 'star selector + leaf blocks (IB2)', 'pseudoword benchmark only'),
                     {'verdict': result['verdict']})
        mlflow.log_dict(result, 'results.json')
        for f_ in ('run_s1.py', 'modal_s1.py'):
            mlflow.log_artifact(str(ROOT/'scripts'/f_), 'source_snapshot')
        print('RUN', run.info.run_id)
    print(json.dumps({k: v for k, v in result.items() if k not in ('summary_pooled', 'summary_by_tertile', 'per_target', 'manifest')}, indent=1, default=str))
