"""E1b dev selection (W2E_V4_E1B_AMENDMENT.md). Reads the dev splits only."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
import audit_gaussian_comparison as A
from w2e_v4_e1 import CLEAN, DEV, top_right
from word_energy.w2e import wikilex as W

OUT = ROOT / 'experiments/w2e/v4_e1b'
SPLITS = (132, 300, 450, 600)
LAMBDAS = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0)
SEED, DRAWS = 17, 10000


def rotation(k):
    return np.linalg.qr(np.random.default_rng(SEED).normal(size=(k, k)))[0]


def main():
    if (OUT / 'dev.json').exists():
        raise SystemExit('Refusing to overwrite dev.json')
    manifest = json.loads((CLEAN / 'manifest.json').read_text())
    words = [A.norm(w) for w in json.loads((ROOT / 'hf_release/word2energy-v3/vocab.json').read_text(encoding='utf-8'))]
    index = {w: i for i, w in enumerate(words)}
    v3 = load_file(str(ROOT / 'hf_release/word2energy-v3/model.safetensors'))['fields'].astype(np.float64)
    wide = load_file(str(ROOT / 'hf_release/word2energy-v2/model-wide.safetensors'))['fields'].astype(np.float64)
    V = v3[:, np.any(v3 != 0, axis=0)]
    fit = W.load_stage(ROOT / 'experiments/w2e/wikilex_v1/wikilex_pairs.npz')['fit_allowed']
    sg = np.load(ROOT / 'experiments/w2e/corpus103/word2vec300_standard/word2vec300.npz', allow_pickle=False)
    si = {str(w): i for i, w in enumerate(sg['vocab'])}
    raw = sg['vectors'].astype(np.float64)
    raw = 0.866 * raw / np.linalg.norm(raw, axis=1, keepdims=True)
    S = np.zeros((len(words), raw.shape[1]))
    present = np.array([w in si for w in words])
    S[present] = raw[[si[w] for w in words if w in si]]

    sets = {}
    for name in DEV:
        path = CLEAN / f'{name}.tsv'
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest[name]['clean_sha256']:
            raise ValueError(f'{name} changed')
        rows = [l.split('\t') for l in path.read_text(encoding='utf-8').splitlines()]
        rows = [(a, b, float(v)) for a, b, v in rows if a in index and b in index and a in si and b in si]
        sets[name] = ([index[r[0]] for r in rows], [index[r[1]] for r in rows], np.array([r[2] for r in rows]))

    def scores(fn):
        return {name: fn(l, r) for name, (l, r, _) in sets.items()}

    def evaluate(s):
        out = {name: 100 * A.spearman(sets[name][2], s[name]) for name in DEV}
        out['mean'] = float(np.mean([out[n] for n in DEV]))
        return out

    def bc(f):
        return scores(lambda l, r: A.log_bc(f[l], f[r]))

    def cos(f):
        return scores(lambda l, r: A.cosine(f[l], f[r]))

    wide_basis = top_right(wide[fit], max(SPLITS))
    sg_basis = top_right(S[fit & present], 300)
    v_basis = top_right(V[fit], 900 - min(s for s in SPLITS if s > 132))

    def blocks(arm, k):
        """(v3 block, other block before lambda)."""
        left = V if k == 132 else V @ v_basis[:, :900 - k] @ rotation(900 - k)
        if arm == 'v4':
            right = wide @ wide_basis[:, :k] @ rotation(k)
        elif arm == 'random':
            q = np.linalg.qr(np.random.default_rng(SEED).normal(size=(900, k)))[0]
            right = wide @ q @ rotation(k)
        else:  # classical control: SGNS has 300 dimensions, so k is capped there
            right = S @ sg_basis[:, :min(k, 300)]
        return left, right

    report = {'n': {k: len(v[2]) for k, v in sets.items()}, 'grid': {}, 'selected': {}, 'max_abs_field': {}}
    selected_scores = {}
    for name, s in (('v3', bc(v3)), ('v2_wide', bc(wide)), ('sgns300', cos(S))):
        selected_scores[name] = s
        report['selected'][name] = evaluate(s)

    best_fields = None
    for arm in ('v4', 'random', 'cosine_sgns'):
        best, grid = None, {}
        for k in SPLITS:
            left, right = blocks(arm, k)
            for lam in LAMBDAS:
                joined = np.concatenate([left, lam * right], axis=1)
                top = float(np.abs(joined).max())
                if arm != 'cosine_sgns' and top > .5:
                    grid[f'{k},{lam}'] = None
                    continue
                s = cos(joined) if arm == 'cosine_sgns' else bc(joined)
                res = evaluate(s)
                grid[f'{k},{lam}'] = res
                if best is None or res['mean'] > best[0]['mean']:  # loop order gives the tie rule
                    best = (res, k, lam, s)
                    if arm == 'v4':
                        best_fields, report['max_abs_field']['v4'] = joined.astype(np.float32), top
        report['grid'][arm] = grid
        report['selected'][arm] = {'k': best[1], 'lambda': best[2], **best[0]}
        selected_scores[arm] = best[3]

    best, grid = None, {}
    for lam in LAMBDAS:
        if np.abs(lam * wide).max() > .5:
            grid[str(lam)] = None
            continue
        s = scores(lambda l, r: A.log_bc(v3[l], v3[r]) + A.log_bc(lam * wide[l], lam * wide[r]))
        grid[str(lam)] = evaluate(s)
        if best is None or grid[str(lam)]['mean'] > best[0]['mean']:
            best = (grid[str(lam)], lam, s)
    report['grid']['sum1800'] = grid
    report['selected']['sum1800'] = {'lambda': best[1], **best[0]}
    selected_scores['sum1800'] = best[2]

    rng = np.random.default_rng(20261223)
    draws = {n: rng.integers(0, len(v[2]), (DRAWS, len(v[2]))) for n, v in sets.items()}

    def boot(s):
        return np.mean([[100 * A.spearman(sets[n][2][d], s[n][d]) for d in draws[n]] for n in DEV], axis=0)

    base = boot(selected_scores['v4'])
    report['v4_minus'] = {}
    for other in ('v3', 'v2_wide', 'sgns300', 'random', 'cosine_sgns', 'sum1800'):
        diff = base - boot(selected_scores[other])
        report['v4_minus'][other] = {'point': report['selected']['v4']['mean'] - report['selected'][other]['mean'],
                                     'ci95': np.percentile(diff, [2.5, 97.5]).tolist()}

    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / 'selected_fields.npz', fields=best_fields)
    report['selected_fields_sha256'] = hashlib.sha256((OUT / 'selected_fields.npz').read_bytes()).hexdigest()
    (OUT / 'dev.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({'selected': report['selected'], 'v4_minus': report['v4_minus'],
                      'max_abs_field': report['max_abs_field']}, indent=1))
    for arm, grid in report['grid'].items():
        print(arm, {k: (round(v['mean'], 1) if v else None) for k, v in grid.items()})

    import mlflow
    mlflow.set_tracking_uri('sqlite:///' + (ROOT / 'tracking/mlflow.db').as_posix())
    mlflow.set_experiment('word2energy-v4-e1')
    with mlflow.start_run(run_name='dev_selection_e1b') as run:
        mlflow.set_tags({'execution_tier': 'classical_reference', 'device_class': 'cpu_gpu_simulator',
                         'split': 'dev_only', 'model_family': 'unary Ising', 'graph': '900 spins, degree 0'})
        mlflow.log_params({'energy': 'E=-h.s', 'encoding': '{-1,+1}', 'beta': 1.0, 'sampler': 'none (closed form)',
                           'seed': SEED, 'k_v4': report['selected']['v4']['k'],
                           'lambda_v4': report['selected']['v4']['lambda']})
        for name, res in report['selected'].items():
            for key in (*DEV, 'mean'):
                mlflow.log_metric(f'{name}.{key}', res[key])
        for path in (OUT / 'dev.json', CLEAN / 'manifest.json', ROOT / 'notes/W2E_V4_E1B_AMENDMENT.md', Path(__file__)):
            mlflow.log_artifact(str(path))
        print('MLFLOW', run.info.run_id)


if __name__ == '__main__':
    main()
