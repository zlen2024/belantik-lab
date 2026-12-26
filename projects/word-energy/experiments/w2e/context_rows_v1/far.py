"""Far window control: for each scoring occurrence, another 8+8 window from the same article, centre 100-400 tokens away, no original word visible.  python far.py dev|test"""
import json, sys, numpy as np; import panel as p
part = sys.argv[1]; T, art, seen, _ = p.reserved(part); k = np.load(p.OUT / f"{part}_eval_key_SCORE_ONLY.npz"); x = np.load(p.OUT / f"{part}_eval_x.npz"); o = [r for q in json.loads((p.OUT / f"{part}_pairs_SCORE_ONLY.json").read_text()) for r in q["rank"]]; hide = np.zeros(65536, bool); hide[o] = True
w, _ = p.windows(T, k["pos"], hide); assert (w == x["ctx"]).all(), "stream does not match the panel"
end = np.r_[art[1:], len(T)]; r = np.random.default_rng(8); out = np.full_like(w, p.OOV); ok = np.zeros(len(w), bool)
for i, (q, a) in enumerate(zip(k["pos"], k["art"])):
    d = r.permutation(np.r_[-400:-99, 100:401])[:200] + q; d = d[(d >= art[a]) & (d < end[a])]
    if len(d) == 0: continue
    v, _ = p.windows(T, d, hide); g = np.flatnonzero((p.use_[v].sum(1) >= p.MINCTX) & (T[d] != p.EOR))
    if len(g): out[i] = v[g[0]]; ok[i] = True
np.savez(p.OUT / f"far_{part}.npz", ctx=out, ok=ok); print("far windows", ok.mean())
