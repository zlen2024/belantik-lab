"""Paired pair bootstrap: v5 and v5r against SGNS 300 and Google News cosine on the four target sets."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_gaussian_comparison as A
OUT = A.ROOT / 'experiments/w2e/v5_gnews'
path = OUT / 'bootstrap.json'
if path.exists():
    raise SystemExit('Refusing to overwrite')
words = json.loads((A.ROOT / 'hf_release/word2energy-v3/vocab.json').read_text(encoding='utf-8'))
index = {w: i for i, w in enumerate(words)}
h = {a: np.load(OUT / f'{a}_fields.npz')['fields'] for a in ('v5', 'v5r')}
G = np.load(OUT / 'gnews_rows.npz')['vectors']
sg = np.load(A.ROOT / 'experiments/w2e/corpus103/word2vec300_standard/word2vec300.npz', allow_pickle=False)
si = {str(w): i for i, w in enumerate(sg['vocab'])}
rng = np.random.default_rng(20261223)
out = []
for name, rows in A.load_sets().items():
    if name not in ('WordSim', 'WordSim-S', 'WordSim-R', 'MC'):
        continue
    rows = [r for r in rows if all(w in index and w in si for w in r[:2])]
    l, r = [index[x[0]] for x in rows], [index[x[1]] for x in rows]
    gold = np.array([x[2] for x in rows])
    s = {a: A.log_bc(f[l], f[r]) for a, f in h.items()}
    s['sgns'] = A.cosine(sg['vectors'][[si[x[0]] for x in rows]], sg['vectors'][[si[x[1]] for x in rows]])
    s['gnews'] = A.cosine(G[l], G[r])
    draws = rng.integers(0, len(rows), (10000, len(rows)))
    rho = {k: np.array([A.spearman(gold[d], v[d]) for d in draws]) * 100 for k, v in s.items()}
    for arm in ('v5', 'v5r'):
        for base in ('sgns', 'gnews'):
            point = 100 * (A.spearman(gold, s[arm]) - A.spearman(gold, s[base]))
            ci = np.percentile(rho[arm] - rho[base], [2.5, 97.5])
            out.append({'benchmark': name, 'arm': arm, 'baseline': base, 'point': point, 'ci95': ci.tolist()})
            print(name, arm, '-', base, round(point, 2), [round(float(c), 2) for c in ci])
path.write_text(json.dumps(out, indent=2))
