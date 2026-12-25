"""Count-based reference (PPMI cosine) from WikiText-103 articles that no SGNS study used (ranks 450+ of the hashed pool). No trained model is read here."""
import hashlib, importlib.util, json
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; s = importlib.util.spec_from_file_location("d1", H.parent / "sgns_scale_v1/data.py"); d1 = importlib.util.module_from_spec(s); s.loader.exec_module(d1)
from scripts.build_wikitext2_document_data import TOK
z = np.load(d1.V1 / "runs/data.npz"); words = [str(w) for w in z["words"]]; idx = {w: i for i, w in enumerate(words)}; pool = {}
for t, rows in d1.wt103_articles(d1.wt2_titles()):
    if len(rows) >= 5: pool[t] = rows
    if len(pool) >= 2000: break
o = sorted(pool, key=lambda t: hashlib.sha256(("spin-scale-v2:" + t).encode()).hexdigest()); M = json.loads((H.parent / "sgns_chain_v1/test2_manifest.json").read_text())
h = lambda a: hashlib.sha256("\n".join(sorted(a)).encode()).hexdigest(); assert h(o[250:450]) == M["title_sha"]; use = o[450:]
C = np.zeros((1000, 1000)); n = 0
for t in use:
    for r in pool[t]:
        x = np.array([idx.get(w, -1) for w in TOK.findall(r.lower())], int); n += len(x)
        for k in range(1, 6):
            a, b = x[:-k], x[k:]; m = (a >= 0) & (b >= 0); np.add.at(C, (a[m], b[m]), 1); np.add.at(C, (b[m], a[m]), 1)
q = C.sum(0) ** .75; q /= q.sum(); P = np.log(np.maximum(C, 1e-12) / (np.maximum(C.sum(1, keepdims=True), 1) * np.maximum(q, 1e-12))); P = np.where(C > 0, np.maximum(P, 0), 0)
U = P / np.maximum(np.linalg.norm(P, axis=1, keepdims=True), 1e-12); np.savez_compressed(H / "runs/reference.npz", sim=U @ U.T, words=np.array(words), count=z["count"])
i = dict(articles=len(use), tokens=n, title_sha=h(use), sha256=hashlib.sha256((H / "runs/reference.npz").read_bytes()).hexdigest(), method="PPMI, window 5, context smoothing .75, 1000 context words, cosine", disjoint_from="all FIT/DEV/TEST articles of the SGNS studies"); (H / "reference_manifest.json").write_text(json.dumps(i, indent=1)); print(i)
