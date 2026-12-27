"""Part 2/3, THRML: 8 query words against all 1000 words. argv: D seed T_hub"""
import sys; A = sys.argv[1:]; sys.argv = ["", A[0], A[1], "200", "0"]
import t2
from lib import *
from scipy.stats import spearmanr
D, s, T = map(int, A); e = emb(D, s); M = D // c; Z = np.load("../meaning_v1/runs/reference.npz")["sim"]; qs = np.random.default_rng(8).choice(1000, 8, replace=False); R = {}
un = lambda u: u / np.linalg.norm(u, axis=1, keepdims=True); C0 = un(e[0]); cs = C0[qs] @ C0.T; ok = np.ones((8, 1000), bool); ok[np.arange(8), qs] = False
def stat(x):
    x = x.reshape(8, 1000) + 1e-9 * np.random.default_rng(0).random((8, 1000)); r = [], [], [], []
    for i in range(8):
        o = np.where(ok[i])[0]; a, b, z = x[i, o], cs[i, o], Z[qs[i], o]; top = set(np.argsort(-b)[:10]); ia = np.argsort(-a)
        for l, v in zip(r, (spearmanr(a, b)[0], len(top & set(ia[:10])) / 10, len(top & set(ia[:50])) / 10, spearmanr(a, z)[0])): l.append(v)
    return [float(np.mean(l)) for l in r]
print(f"D={D} s={s}  [rho cosine, recall@10, top10 in 50, rho usage EXPLORATORY]\n cosine", np.round(stat(cs.ravel()), 3), flush=True); R["cosine"] = stat(cs.ravel())
for nm, U in (("raw", e[0]), ("unit .8", C0 * .8 * D ** .5)):
    h, g = np.repeat(U[qs], 1000, 0).astype(np.float32), np.tile(U, (8, 1)).astype(np.float32)
    ec = .5 * float(np.arccosh(np.cosh(2.7) * np.cosh(.9) / np.cosh(.9) ** 2)); F_ = t2.exact(.9, .9, ec); R[f"{nm} aux exact"] = stat(np.asarray(F_(h, g))[:, 0]); print(nm, "aux exact", np.round(R[f"{nm} aux exact"], 3))
    y = t2.counts(jax.random.key(5), .9, .9, ec, h, g, 1040, 4)[4:]
    for S in (16, 64, 256, 1024): R[f"{nm} aux {S}"] = stat(y[:S // 4].mean(0)); print(nm, "aux THRML", S, np.round(R[f"{nm} aux {S}"], 3), flush=True)
    p = np.asarray(rw.marginals(ev(h, g), 1.).mean(-1)); R[f"{nm} hub exact"] = stat(p); print(nm, "hub exact f=0", np.round(R[f"{nm} hub exact"], 3))
    if T:
        Y = np.asarray(hubs(jax.random.key(6), M, 1., 0., h[:], g[:], T, 128)).astype(np.float32).mean(1)
        for S in (256, 1024, 4096):
            if S + 256 <= T: R[f"{nm} hub {S}"] = stat(Y[2:2 + S // 128].mean(0)); print(nm, "hub THRML", S, np.round(R[f"{nm} hub {S}"], 3), flush=True)
(OUT / f"t5_D{D}_s{s}.json").write_text(json.dumps(R, default=float))
