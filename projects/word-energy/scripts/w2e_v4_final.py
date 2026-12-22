"""One-time final evaluation of the frozen E1b v4 (W2E_V4_E1B_AMENDMENT.md).

Rebuilds every arm with the configuration stored in dev.json, checks that it
reproduces the recorded dev scores, and only then reads the final sets.
"""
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
from w2e_v4_e1b import OUT, SEED, SPLITS, rotation
from word_energy.w2e import wikilex as W

FINAL = ('final_simverb', 'final_mturk771', 'final_rw')
DRAWS, BOOT_SEED = 10000, 20261223


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    out = OUT / 'final.json'
    if out.exists():
        raise SystemExit('Final already opened; refusing to run again')
    dev = json.loads((OUT / 'dev.json').read_text())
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

    if sha(OUT / 'selected_fields.npz') != dev['selected_fields_sha256']:
        raise ValueError('v4 fields changed')
    v4 = np.load(OUT / 'selected_fields.npz')['fields'].astype(np.float64)

    v_basis = top_right(V[fit], 900 - min(s for s in SPLITS if s > 132))
    left = lambda k: V if k == 132 else V @ v_basis[:, :900 - k] @ rotation(900 - k)
    cfg = dev['selected']
    k = cfg['random']['k']
    q = np.linalg.qr(np.random.default_rng(SEED).normal(size=(900, k)))[0]
    random = np.concatenate([left(k), cfg['random']['lambda'] * (wide @ q @ rotation(k))], axis=1)
    k = cfg['cosine_sgns']['k']
    classical = np.concatenate([left(k), cfg['cosine_sgns']['lambda'] * (S @ top_right(S[fit & present], 300)[:, :min(k, 300)])], axis=1)
    lam = cfg['sum1800']['lambda']

    bc = lambda f: (lambda l, r: A.log_bc(f[l], f[r]))
    cos = lambda f: (lambda l, r: A.cosine(f[l], f[r]))
    arms = {
        'v4': bc(v4), 'v3': bc(v3), 'v2_wide': bc(wide), 'sgns300': cos(S), 'random': bc(random),
        'cosine_sgns': cos(classical),
        'sum1800': lambda l, r: A.log_bc(v3[l], v3[r]) + A.log_bc(lam * wide[l], lam * wide[r]),
    }

    def load(name):
        path = CLEAN / f'{name}.tsv'
        if sha(path) != manifest[name]['clean_sha256']:
            raise ValueError(f'{name} changed')
        rows = [l.split('\t') for l in path.read_text(encoding='utf-8').splitlines()]
        rows = [(a, b, float(v)) for a, b, v in rows if a in index and b in index and a in si and b in si]
        return [index[r[0]] for r in rows], [index[r[1]] for r in rows], np.array([r[2] for r in rows])

    for name in DEV:
        l, r, gold = load(name)
        for arm, fn in arms.items():
            got = 100 * A.spearman(gold, fn(l, r))
            if abs(got - cfg[arm][name]) > 1e-3:
                raise ValueError(f'dev not reproduced: {arm} {name} {got} != {cfg[arm][name]}')
    print('DEV_REPRODUCED', flush=True)

    rng = np.random.default_rng(BOOT_SEED)
    report = {'dev_json_sha256': sha(OUT / 'dev.json'), 'sets': {}}
    boots = {}
    for name in FINAL:
        l, r, gold = load(name)
        scores = {arm: fn(l, r) for arm, fn in arms.items()}
        draws = rng.integers(0, len(gold), (DRAWS, len(gold)))
        boots[name] = {arm: np.array([100 * A.spearman(gold[d], s[d]) for d in draws]) for arm, s in scores.items()}
        point = {arm: 100 * A.spearman(gold, s) for arm, s in scores.items()}
        report['sets'][name] = {'n': len(gold), 'score': point, 'v4_minus': {
            arm: {'point': point['v4'] - point[arm],
                  'ci95': np.percentile(boots[name]['v4'] - boots[name][arm], [2.5, 97.5]).tolist()}
            for arm in arms if arm != 'v4'}}
        print(name, len(gold), {a: round(v, 2) for a, v in point.items()}, flush=True)

    mean = {arm: float(np.mean([report['sets'][n]['score'][arm] for n in FINAL])) for arm in arms}
    report['mean_score'] = mean
    report['mean_v4_minus'] = {arm: {'point': mean['v4'] - mean[arm], 'ci95': np.percentile(
        np.mean([boots[n]['v4'] - boots[n][arm] for n in FINAL], axis=0), [2.5, 97.5]).tolist()}
        for arm in arms if arm != 'v4'}
    sets = report['sets']
    criteria = {
        'i_relatedness_beats_v3': sets['final_mturk771']['v4_minus']['v3']['ci95'][0] > 0,
        'ii_similarity_within_1_of_v3': all(sets[n]['v4_minus']['v3']['point'] >= -1 for n in ('final_simverb', 'final_rw')),
        'iii_mean_beats_v2_wide': report['mean_v4_minus']['v2_wide']['ci95'][0] > 0,
    }
    report['criteria'] = criteria
    report['verdict'] = 'PASS' if all(criteria.values()) else 'FAIL'
    out.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({'sets': {n: v['v4_minus'] for n, v in sets.items()}, 'mean_score': mean,
                      'mean_v4_minus': report['mean_v4_minus'], 'criteria': criteria,
                      'verdict': report['verdict']}, indent=1))

    import mlflow
    mlflow.set_tracking_uri('sqlite:///' + (ROOT / 'tracking/mlflow.db').as_posix())
    mlflow.set_experiment('word2energy-v4-e1')
    with mlflow.start_run(run_name='final_once') as run:
        mlflow.set_tags({'execution_tier': 'classical_reference', 'device_class': 'cpu_gpu_simulator',
                         'split': 'final', 'model_family': 'unary Ising', 'verdict': report['verdict']})
        for arm, v in mean.items():
            mlflow.log_metric(f'{arm}.mean_final', v)
        for n, v in sets.items():
            for arm, s in v['score'].items():
                mlflow.log_metric(f'{arm}.{n}', s)
        for path in (out, OUT / 'dev.json', CLEAN / 'manifest.json', Path(__file__)):
            mlflow.log_artifact(str(path))
        print('MLFLOW', run.info.run_id)


if __name__ == '__main__':
    main()
