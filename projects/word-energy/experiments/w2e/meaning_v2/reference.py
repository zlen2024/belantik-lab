"""Usage reference: PPMI cosine from the 13,051 TRAIN-pool articles (hash rank 12,000+) that were never tokenised for training. No embedding is read."""
import hashlib, json, sys, time
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; S = H.parent / "sgns_vocab5k_v1"; sys.path[:0] = [str(S), str(H.parents[2])]
from titles import FILES, articles, h
from scripts.build_wikitext2_document_data import TOK
V = 5000; t0 = time.time(); D = S / "runs/data"; T = json.loads((D / "split.json").read_text()); use = set(T["train"][12_000:]); assert not use & (set(T["train"][:12_000]) | set(T["dev"]) | set(T["test"]) | set(T["skip_old"]))
z = np.load(D / "vocab.npz"); words = z["words"][:V]; idx = {w: i for i, w in enumerate(words.tolist())}; C = np.zeros(V * V, np.float32); buf, n, m = [], 0, 0; sep = [-1] * 5
def flush():
    global buf
    x = np.array(buf, np.int64); buf = []
    for k in range(1, 6): a, b = x[:-k], x[k:]; o = (a >= 0) & (b >= 0); u, q = np.unique(a[o] * V + b[o], return_counts=True); C[u] += q
seen = set()
for f in FILES:
    for t, rows in articles(f):
        if t not in use or len(rows) < 5: continue
        seen.add(t)
        for r in rows: w = TOK.findall(r.lower()); n += len(w); buf += [idx.get(q, -1) for q in w] + sep
        if len(buf) > 2_000_000: flush()
    print(f.name, len(seen), n, f"{time.time() - t0:.0f}s", flush=True)
flush(); C = C.reshape(V, V); C = C + C.T; q = C.sum(0) ** .75; q /= q.sum(); r = np.maximum(C.sum(1, keepdims=True), 1)
with np.errstate(divide="ignore"): P = np.maximum(np.log(C / (r * np.maximum(q, 1e-12))), 0).astype(np.float32)
P /= np.maximum(np.linalg.norm(P, axis=1, keepdims=True), 1e-12); np.savez(H / "runs/reference.npz", sim=(P @ P.T).astype(np.float32), words=words, count=z["count"][:V])
i = dict(articles=len(seen), tokens=n, title_sha=h(seen), sha256=hashlib.sha256((H / "runs/reference.npz").read_bytes()).hexdigest(), method="PPMI, window 5, context smoothing .75, 5,000 context words, cosine", disjoint_from="training, DEV and TEST articles of sgns_vocab5k_v1 and all earlier studies"); (H / "reference_manifest.json").write_text(json.dumps(i, indent=1)); print(i, f"{time.time() - t0:.0f}s")
