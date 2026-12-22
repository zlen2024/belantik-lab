"""Paired pair-level bootstrap of Spearman differences, then log the audit to local MLflow.

Pairs share words, so these intervals are descriptive and probably too narrow.
"""
import json
import sys
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_gaussian_comparison as A

DRAWS, SEED = 10000, 20261223


def main():
    out = A.BENCH / 'bootstrap_2026-12-23.json'
    if out.exists():
        raise SystemExit(f'Refusing to overwrite {out}')
    R = A.ROOT
    words = json.loads((R / 'hf_release/word2energy-v3/vocab.json').read_text(encoding='utf-8'))
    index = {w: i for i, w in enumerate(words)}
    v3 = load_file(str(R / 'hf_release/word2energy-v3/model.safetensors'))['fields']
    wide = load_file(str(R / 'hf_release/word2energy-v2/model-wide.safetensors'))['fields']
    sg = np.load(R / 'experiments/w2e/corpus103/word2vec300_standard/word2vec300.npz', allow_pickle=False)
    si = {str(w): i for i, w in enumerate(sg['vocab'])}
    vectors = sg['vectors']
    rng = np.random.default_rng(SEED)
    results = []
    for name, rows in A.load_sets().items():
        rows = [r for r in rows if all(w in index and w in si for w in r[:2])]
        l, r = [index[x[0]] for x in rows], [index[x[1]] for x in rows]
        gold = np.array([x[2] for x in rows])
        a, b = A.log_bc(v3[l], v3[r]), A.log_bc(wide[l], wide[r])
        scores = {'v3': a, 'v2_wide': b, 'sum': a + b,
                  'sgns': A.cosine(vectors[[si[x[0]] for x in rows]], vectors[[si[x[1]] for x in rows]])}
        draws = rng.integers(0, len(rows), (DRAWS, len(rows)))
        rho = {k: np.array([A.spearman(gold[d], v[d]) for d in draws]) * 100 for k, v in scores.items()}
        row = {'benchmark': name, 'n': len(rows)}
        for k in ('v3', 'v2_wide', 'sum'):
            row[f'{k}_minus_sgns'] = {
                'point': 100 * (A.spearman(gold, scores[k]) - A.spearman(gold, scores['sgns'])),
                'ci95': np.percentile(rho[k] - rho['sgns'], [2.5, 97.5]).tolist()}
        results.append(row)
        print(name, {k: (round(v['point'], 2), [round(x, 2) for x in v['ci95']])
                     for k, v in row.items() if isinstance(v, dict)}, flush=True)
    out.write_text(json.dumps({'draws': DRAWS, 'seed': SEED, 'results': results}, indent=2), encoding='utf-8')

    import mlflow
    mlflow.set_tracking_uri('sqlite:///' + (R / 'tracking/mlflow.db').as_posix())
    mlflow.set_experiment('word2energy-gaussian-benchmark-audit')
    with mlflow.start_run(run_name='audit_2026-12-23') as run:
        mlflow.set_tags({'execution_tier': 'classical_reference', 'device_class': 'cpu_gpu_simulator',
                         'status': 'exploratory_seen_benchmarks'})
        mlflow.log_params({'energy': 'E=-h.s', 'encoding': '{-1,+1}', 'beta': 1.0, 'readout': 'exact log-BC',
                           'sampler': 'none (closed form)', 'bootstrap_draws': DRAWS, 'seed': SEED})
        for row in results:
            for k, v in row.items():
                if isinstance(v, dict):
                    mlflow.log_metric(f"{row['benchmark']}.{k}", v['point'])
        for f in ('audit_2026-12-23.json', 'followup_2026-12-23.json', out.name, 'results.json'):
            mlflow.log_artifact(str(A.BENCH / f))
        for f in ('audit_gaussian_comparison.py', 'audit_gaussian_followup.py', 'audit_gaussian_bootstrap.py'):
            mlflow.log_artifact(str(R / 'scripts' / f))
        print('MLFLOW', run.info.run_id)


if __name__ == '__main__':
    main()
