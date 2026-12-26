"""Far window control: for each DEV scoring occurrence, another 8+8 window from the same article, centre 100-400 tokens away, no original word visible."""
import sys, numpy as np; from pathlib import Path; H = Path(__file__).resolve().parent; C = H.parents[2] / ".tmp/tracks4/C"; sys.path.insert(0, str(C)); import panel as p
T, art, seen, _ = p.reserved("dev"); k = np.load(C / "dev_eval_key_SCORE_ONLY.npz"); x = np.load(C / "dev_eval_x.npz"); import json; o = [r for q in json.loads((C / "dev_pairs_SCORE_ONLY.json").read_text()) for r in q["rank"]]; hide = np.zeros(65536, bool); hide[o] = True
w, _ = p.windows(T, k["pos"], hide); assert (w == x["ctx"]).all(), "stream does not match the panel"
end = np.r_[art[1:], len(T)]; r = np.random.default_rng(8); out = np.full_like(w, p.OOV); ok = np.zeros(len(w), bool)
for i, (q, a) in enumerate(zip(k["pos"], k["art"])):
    d = r.permutation(np.r_[-400:-99, 100:401])[:200] + q; d = d[(d >= art[a]) & (d < end[a])]
    if len(d) == 0: continue
    v, _ = p.windows(T, d, hide); g = np.flatnonzero((p.use_[v].sum(1) >= p.MINCTX) & (T[d] != p.EOR))
    if len(g): out[i] = v[g[0]]; ok[i] = True
np.savez(H / "runs/far_dev.npz", ctx=out, ok=ok); print("far windows", ok.mean())
