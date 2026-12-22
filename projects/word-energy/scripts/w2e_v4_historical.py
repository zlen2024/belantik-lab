"""Frozen v4 on the reused 60-word synonym panel (same metric as the v2/v3 cards)."""
import json, sys
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'hf_release/word2energy-v3'))
from w2e import affinity
from word_energy.w2e import big

v3 = load_file(str(ROOT / 'hf_release/word2energy-v3/model.safetensors'))
wide = load_file(str(ROOT / 'hf_release/word2energy-v2/model-wide.safetensors'))
ids = v3['ids']
assert np.array_equal(ids, wide['ids']), 'v3 and v2-wide rows differ'
words = json.loads((ROOT / 'hf_release/word2energy-v3/vocab.json').read_text(encoding='utf-8'))
row = {w: i for i, w in enumerate(words)}
panel = big.load_panel()[2]
models = {'v3': v3['fields'], 'v4': np.load(ROOT / 'experiments/w2e/v4_e1b/selected_fields.npz')['fields']}
out = {}
for name, h in models.items():
    h = h.astype(np.float64); rr = []
    for p in panel:
        a = row[p['anchor']]; s = affinity(h[a], h); s[a] = -np.inf
        top = np.lexsort((ids, -s))[:10]; gold = {row[w] for w in p['gold_in_vocab']}
        rank = next((k + 1 for k, i in enumerate(top) if int(i) in gold), None)
        rr.append(1 / rank if rank else 0.0)
    out[name] = {'anchors': len(rr), 'MRR10': float(np.mean(rr)), 'hits': int(np.count_nonzero(rr))}
    print(name, out[name], flush=True)
assert abs(out['v3']['MRR10'] - 0.2855291005291006) < 1e-9, 'v3 not reproduced'
(ROOT / 'experiments/w2e/v4_e1b/historical60.json').write_text(json.dumps(out, indent=2))
