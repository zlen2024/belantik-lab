"""Teacher rows for the first N words of the sgns_vocab5k_v1 vocabulary, from files already on this machine (nothing downloaded)."""
import json, hashlib; from pathlib import Path; import numpy as np; from safetensors import safe_open
H = Path(__file__).resolve().parent; P = H.parents[2]; N = 30_000
w = np.load(H.parent / "sgns_vocab5k_v1/runs/data/vocab.npz")["words"][:N].tolist(); big = {x: i for i, x in enumerate(json.loads((P / "hf_release/word2energy-v4/vocab.json").read_text(encoding="utf8")))}; ix = np.array([big.get(x, -1) for x in w]); ok = ix >= 0; k = np.where(ok, ix, 0)
z = np.load(P / "experiments/w2e/v5_gnews/gnews_rows.npz"); g = z["vectors"][k].astype(np.float16); gf = z["found"][k] * ok; del z
with safe_open(P / "hf_release/word2energy-v3/model.safetensors", "np") as f: n = list(f.keys()); print(n); key = [q for q in n if "field" in q][0]; q = f.get_tensor(key)[k][:, :768].astype(np.float16)
z = np.load(P / "experiments/w2e/corpus103/word2vec300_standard/word2vec300.npz"); sv = {x: i for i, x in enumerate(z["vocab"].tolist())}; six = np.array([sv.get(x, -1) for x in w]); s = z["vectors"][np.maximum(six, 0)].astype(np.float16)
np.savez(H / "runs/teacher.npz", words=np.array(w), gnews=g, gnews_ok=gf > 0, v3=q, v3_ok=ok, sgns300=s, sgns300_ok=six >= 0); f = H / "runs/teacher.npz"
print({a: [int(b[:m].sum()) for m in (5000, 20000, N)] for a, b in dict(gnews=gf > 0, v3=ok, sgns300=six >= 0).items()}, f.stat().st_size >> 20, "MB", hashlib.sha256(f.read_bytes()).hexdigest())
G = lambda v: v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
for a in (g, q, s):
    u = G(a.astype(np.float32)[:5000]); print([[w[j] for j in np.argsort(-u @ u[w.index(t)])[1:6]] for t in ("money", "car", "river")])
