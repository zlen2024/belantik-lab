"""EXPLORATORY diagnostic (not preregistered, not a gate): synonym ranking restricted to the 20k most frequent candidates."""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np
from word_energy.w2e import big, r0, experiment as X
OUT = big.OUT; K = 20000
LR = {"B": 0.03, "sgns_u6": 0.01, "sgns_sb11": 0.003, "sgns_u50": 0.01}
READ = {"B": "hellinger", "sgns_u6": "cosine_U", "sgns_sb11": "cosine_U", "sgns_u50": "cosine_U"}
vocab, idx, elig = big.load_panel()
el = [e for e in elig if idx[e["anchor"]] < K and any(idx[w] < K for w in e["gold_in_vocab"])]
a_idx = np.array([idx[e["anchor"]] for e in el]); gold = [set(idx[w] for w in e["gold_in_vocab"] if idx[w] < K) for e in el]
res = {"K": K, "n_anchors": len(el), "note": "exploratory; candidate set = 20k most frequent; not comparable to the preregistered 150k gate"}
for arm, lr in LR.items():
    m = []
    for s in (17, 29, 43):
        p, _ = X.load_params(OUT / f"runs/{arm}_s{s}_lr{lr:g}/params.npz")
        S = big.similarity_readouts(arm, p, big._tables(arm, p), a_idx)[READ[arm]][:, :K]
        mrr, hit, _ = r0.metrics_from_order(r0.rank_rows(S, a_idx), gold); m.append((mrr.mean(), hit.mean()))
    res[arm] = {"MRR10_per_seed": [float(x[0]) for x in m], "Hit10_per_seed": [float(x[1]) for x in m]}
    print(arm, res[arm], flush=True)
(OUT / "diag_top20k.json").write_text(json.dumps(res, indent=1))
