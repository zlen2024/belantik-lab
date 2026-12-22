"""60-word synonym panel for the Google News v4 checkpoint (chunked, same metric as the cards)."""
import json, sys
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'hf_release/word2energy-v3'))
from w2e import nearest  # noqa: E402  (same scoring as the released CLI)
from word_energy.w2e import big

ids = load_file(str(ROOT / 'hf_release/word2energy-v3/model.safetensors'))['ids']
words = json.loads((ROOT / 'hf_release/word2energy-v3/vocab.json').read_text(encoding='utf-8'))
row = {w: i for i, w in enumerate(words)}
panel = big.load_panel()[2]
from w2e import affinity
out = {}
for name, path in (('v4_base', 'v4_e1b/selected_fields.npz'), ('v4_gnews', 'v5_gnews/v5r_fields.npz')):
    h = np.load(ROOT / 'experiments/w2e' / path)['fields']
    rr = []
    for p in panel:
        a = row[p['anchor']]
        s = np.concatenate([affinity(h[a], h[i:i + 4096]) for i in range(0, len(h), 4096)])
        s[a] = -np.inf
        top = np.lexsort((ids, -s))[:10]
        gold = {row[w] for w in p['gold_in_vocab']}
        rank = next((k + 1 for k, i in enumerate(top) if int(i) in gold), None)
        rr.append(1 / rank if rank else 0.0)
    out[name] = {'MRR10': float(np.mean(rr)), 'hits': int(np.count_nonzero(rr))}
    print(name, out[name], flush=True)
assert abs(out['v4_base']['MRR10'] - 0.25675264550264554) < 1e-9, 'base v4 not reproduced'
(ROOT / 'experiments/w2e/v5_gnews/historical60.json').write_text(json.dumps(out, indent=2))
