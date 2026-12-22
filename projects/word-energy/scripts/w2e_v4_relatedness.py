"""Relatedness variant: (k, lambda) picked on MTurk-287 dev alone, then reported on the nine seen sets."""
import json, sys
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'scripts'))
import audit_gaussian_comparison as A
from w2e_v4_e1 import top_right
from w2e_v4_e1b import OUT, SPLITS, rotation
from word_energy.w2e import wikilex as W

path = OUT / 'relatedness_variant.json'
if path.exists():
    raise SystemExit('Refusing to overwrite')
dev = json.loads((OUT / 'dev.json').read_text())
key = max((k for k, v in dev['grid']['v4'].items() if v), key=lambda k: dev['grid']['v4'][k]['dev_mturk287'])
k, lam = int(key.split(',')[0]), float(key.split(',')[1])
v3 = load_file(str(ROOT / 'hf_release/word2energy-v3/model.safetensors'))['fields'].astype(np.float64)
wide = load_file(str(ROOT / 'hf_release/word2energy-v2/model-wide.safetensors'))['fields'].astype(np.float64)
V = v3[:, np.any(v3 != 0, axis=0)]
fit = W.load_stage(ROOT / 'experiments/w2e/wikilex_v1/wikilex_pairs.npz')['fit_allowed']
v_basis = top_right(V[fit], 900 - min(s for s in SPLITS if s > 132))
left = V if k == 132 else V @ v_basis[:, :900 - k] @ rotation(900 - k)
h = np.concatenate([left, lam * (wide @ top_right(wide[fit], max(SPLITS))[:, :k] @ rotation(k))], axis=1).astype(np.float32)
words = json.loads((ROOT / 'hf_release/word2energy-v3/vocab.json').read_text(encoding='utf-8'))
index = {w: i for i, w in enumerate(words)}
old = {r['benchmark']: r for r in json.loads((OUT / 'old_benchmarks.json').read_text())}
out = {'selected_on': 'dev_mturk287', 'k': k, 'lambda': lam, 'max_abs_field': float(np.abs(h).max()), 'results': []}
for name, rows in A.load_sets().items():
    rows = [r for r in rows if r[0] in index and r[1] in index]
    s = 100 * A.spearman([r[2] for r in rows], A.log_bc(h[[index[r[0]] for r in rows]], h[[index[r[1]] for r in rows]]))
    out['results'].append({'benchmark': name, 'v4r': s, **{m: old[name][m] for m in ('v4', 'sgns', 'gaussian_best')}})
    print(name, 'v4r', round(s, 2), 'v4', round(old[name]['v4'], 2), 'sgns', round(old[name]['sgns'], 2), 'gauss', old[name]['gaussian_best'])
print(k, lam, out['max_abs_field'])
path.write_text(json.dumps(out, indent=2))
