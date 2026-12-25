"""TEST-2: 200 WikiText-103 articles never used before: ranks 250-449 of the same hashed order (ranks 0-249 are the DEV/TEST of sgns_scale_v1)."""
import hashlib, importlib.util, json, sys
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; s = importlib.util.spec_from_file_location("d1", H.parent / "sgns_scale_v1/data.py"); d1 = importlib.util.module_from_spec(s); s.loader.exec_module(d1)
from scripts.build_wikitext2_document_data import TOK
z = np.load(d1.V1 / "runs/data.npz"); words = [str(w) for w in z["words"]]; idx = {w: i for i, w in enumerate(words)}; sha = lambda t: hashlib.sha256(("spin-scale-v2:" + t).encode()).hexdigest(); pool = {}
for t, rows in d1.wt103_articles(d1.wt2_titles()):
    if len(rows) >= 5: pool[t] = rows
    if len(pool) >= 2000: break
o = sorted(pool, key=sha); h = lambda a: hashlib.sha256("\n".join(sorted(a)).encode()).hexdigest(); M = json.loads((H.parent / "sgns_scale_v1/data_manifest.json").read_text())
assert h(o[:50]) == M["dev"]["title_sha"] and h(o[50:250]) == M["test"]["title_sha"]; pick = o[250:450]; assert len(pick) == 200
c = z["count"]; f = c / c.sum(); keep = np.minimum(1, np.sqrt(1e-3 / f) + 1e-3 / f); rng = np.random.default_rng(20261226); P, A = [], []
for di, t in enumerate(pick):
    for r in pool[t]:
        x = np.array([idx[w] for w in TOK.findall(r.lower()) if w in idx], int); x = x[rng.random(len(x)) < keep[x]]
        for k in range(1, 6):
            a, b = x[:-k], x[k:]; m = a != b; P += [np.stack([a[m], b[m]], 1), np.stack([b[m], a[m]], 1)]; A.append(np.full(2 * m.sum(), di))
p, d = np.concatenate(P).astype(np.int32), np.concatenate(A).astype(np.int32); n = len(p); k = np.sort(rng.choice(n, 200_000, replace=False)); p, d = p[k], d[k]
out = H / "runs/test2.npz"; assert not out.exists(); np.savez_compressed(out, test_pairs=p, test_doc=d, test_neg=p[rng.integers(0, len(p), (len(p), 20)), 1])
i = dict(articles=200, directed_pairs=n, title_sha=h(pick), sha256=hashlib.sha256(out.read_bytes()).hexdigest(), disjoint_from="sgns_scale_v1 dev and test"); (H / "test2_manifest.json").write_text(json.dumps(i, indent=1)); print(i)
