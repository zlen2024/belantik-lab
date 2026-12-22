"""E1 dev selection (W2E_V4_E1_PROTOCOL.md). Reads the dev splits only."""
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
from word_energy.w2e import wikilex as W

CLEAN = ROOT / 'data/similarity_v4/clean'
OUT = ROOT / 'experiments/w2e/v4_e1'
LAMBDAS = (0.25, 0.5, 1.0, 2.0, 4.0)
DEV = ('dev_simverb', 'dev_mturk287')


def top_right(x, k=132):
    """Top-k right singular vectors, uncentred, via the Gram matrix."""
    values, vectors = np.linalg.eigh(x.T @ x)
    return vectors[:, np.argsort(values)[::-1][:k]]


def main():
    if (OUT / 'dev.json').exists():
        raise SystemExit('Refusing to overwrite dev.json')
    manifest = json.loads((CLEAN / 'manifest.json').read_text())
    words = [A.norm(w) for w in json.loads((ROOT / 'hf_release/word2energy-v3/vocab.json').read_text(encoding='utf-8'))]
    index = {w: i for i, w in enumerate(words)}
    v3 = load_file(str(ROOT / 'hf_release/word2energy-v3/model.safetensors'))['fields'].astype(np.float64)
    wide = load_file(str(ROOT / 'hf_release/word2energy-v2/model-wide.safetensors'))['fields'].astype(np.float64)
    used = np.any(v3 != 0, axis=0)
    if used.sum() != 768:
        raise ValueError('v3 layout changed')
    V = v3[:, used]
    fit = W.load_stage(ROOT / 'experiments/w2e/wikilex_v1/wikilex_pairs.npz')['fit_allowed']

    sg = np.load(ROOT / 'experiments/w2e/corpus103/word2vec300_standard/word2vec300.npz', allow_pickle=False)
    si = {str(w): i for i, w in enumerate(sg['vocab'])}
    raw = sg['vectors'].astype(np.float64)
    raw = 0.866 * raw / np.linalg.norm(raw, axis=1, keepdims=True)
    S = np.zeros((len(words), raw.shape[1]))
    present = np.array([w in si for w in words])
    S[present] = raw[[si[w] for w in words if w in si]]

    projections = {
        'v4': top_right(wide[fit]),
        'random132': np.linalg.qr(np.random.default_rng(17).normal(size=(900, 132)))[0],
    }
    extra = {name: wide @ p for name, p in projections.items()}
    extra['cosine_sgns132'] = S @ top_right(S[fit & present])

    sets = {}
    for name in DEV:
        path = CLEAN / f'{name}.tsv'
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest[name]['clean_sha256']:
            raise ValueError(f'{name} changed')
        rows = [l.split('\t') for l in path.read_text(encoding='utf-8').splitlines()]
        rows = [(a, b, float(v)) for a, b, v in rows if a in index and b in index and a in si and b in si]
        sets[name] = ([index[r[0]] for r in rows], [index[r[1]] for r in rows], np.array([r[2] for r in rows]))

    def evaluate(score):
        out = {name: 100 * A.spearman(gold, score(l, r)) for name, (l, r, gold) in sets.items()}
        out['mean'] = float(np.mean([out[n] for n in DEV]))
        return out

    def arm(name, lam):
        if name == 'sum1800':
            if np.abs(lam * wide).max() > .5:
                return None
            return evaluate(lambda l, r: A.log_bc(v3[l], v3[r]) + A.log_bc(lam * wide[l], lam * wide[r]))
        joined = np.concatenate([V, lam * extra[name]], axis=1)
        if name == 'cosine_sgns132':
            return evaluate(lambda l, r: A.cosine(joined[l], joined[r]))
        if np.abs(joined).max() > .5:
            return None
        return evaluate(lambda l, r: A.log_bc(joined[l], joined[r]))

    report = {'n': {k: len(v[2]) for k, v in sets.items()}, 'grid': {}, 'selected': {}}
    report['selected']['v3'] = evaluate(lambda l, r: A.log_bc(v3[l], v3[r]))
    report['selected']['v2_wide'] = evaluate(lambda l, r: A.log_bc(wide[l], wide[r]))
    report['selected']['sgns300'] = evaluate(lambda l, r: A.cosine(S[l], S[r]))
    for name in ('v4', 'sum1800', 'random132', 'cosine_sgns132'):
        grid = {str(lam): arm(name, lam) for lam in LAMBDAS}
        report['grid'][name] = grid
        best = max((lam for lam in LAMBDAS if grid[str(lam)]), key=lambda lam: (grid[str(lam)]['mean'], -lam))
        report['selected'][name] = {'lambda': best, **grid[str(best)]}

    OUT.mkdir(parents=True, exist_ok=True)
    lam = report['selected']['v4']['lambda']
    fields = np.zeros((len(words), 900), np.float32)
    fields[:, :768] = V
    fields[:, 768:] = lam * extra['v4']
    np.savez(OUT / 'selected_fields.npz', fields=fields)
    report['selected_fields_sha256'] = hashlib.sha256((OUT / 'selected_fields.npz').read_bytes()).hexdigest()
    report['max_abs_field'] = float(np.abs(fields).max())
    (OUT / 'dev.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({'n': report['n'], 'selected': report['selected'], 'max_abs_field': report['max_abs_field']}, indent=1))
    for name, grid in report['grid'].items():
        print(name, {k: (round(v['mean'], 2) if v else None) for k, v in grid.items()})

    import mlflow
    mlflow.set_tracking_uri('sqlite:///' + (ROOT / 'tracking/mlflow.db').as_posix())
    mlflow.set_experiment('word2energy-v4-e1')
    with mlflow.start_run(run_name='dev_selection') as run:
        mlflow.set_tags({'execution_tier': 'classical_reference', 'device_class': 'cpu_gpu_simulator',
                         'split': 'dev_only', 'model_family': 'unary Ising', 'graph': '900 spins, degree 0'})
        mlflow.log_params({'energy': 'E=-h.s', 'encoding': '{-1,+1}', 'beta': 1.0, 'sampler': 'none (closed form)',
                           'seed': 17, 'lambda_v4': lam})
        for name, res in report['selected'].items():
            for k, v in res.items():
                mlflow.log_metric(f'{name}.{k}', v)
        for path in (OUT / 'dev.json', CLEAN / 'manifest.json', ROOT / 'notes/W2E_V4_E1_PROTOCOL.md', Path(__file__)):
            mlflow.log_artifact(str(path))
        print('MLFLOW', run.info.run_id)


if __name__ == '__main__':
    main()
