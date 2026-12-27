"""Part 2, EXACT. Word u centre in s fields, word v centre in t fields. usage/MEN = EXPLORATORY (reference already scored once)."""
from lib import *
sys.path.insert(0, "../meaning_v1"); from metric import Metric
from scipy.stats import spearmanr
mu, mm = Metric("usage", 1, B=2), Metric("men", 1, B=2); I, Jx = np.triu_indices(1000, 1); R = {}
def full(F_, U):
    o = []
    for a in range(0, 1000, 50): o.append(np.asarray(F_(jnp.asarray(np.repeat(U[a:a + 50], 1000, 0)), jnp.asarray(np.tile(U, (50, 1))))).reshape(50, 1000, -1))
    return np.concatenate(o).astype(np.float64)
for D in (24, 48):
    M = D // c; f1 = rw.field_f(M, 1.); lc = lambda x: jnp.logaddexp(x, -x); al = a0 = .9
    @jax.jit
    def F_(h, x):
        lr = ev(h, x); p = rw.marginals(lr + f1, 1.); p5 = rw.marginals(lr, 1.)
        w = jnp.stack([s_ * h + t_ * x + lc(al * (s_ + t_) + a0) + lc(al * (s_ + t_) - a0) for s_, t_ in ((1, 1), (-1, -1), (1, -1), (-1, 1))]); q = jax.nn.softmax(w, 0)
        return jnp.stack([p.mean(-1), p5.mean(-1), p5[:, M // 2], (q[0] + q[1]).sum(-1), p5.mean(-1) * (1 - p5.mean(-1))], -1)
    for s in range(3):
        e = emb(D, s).astype(np.float64); un = lambda u: u / np.linalg.norm(u, axis=1, keepdims=True)
        if s == 0: print(D, "norm centre q", np.quantile(np.linalg.norm(e[0], axis=1), (0, .1, .5, .9, 1)).round(2), "context", np.quantile(np.linalg.norm(e[1], axis=1), (.1, .5, .9)).round(2), flush=True)
        for src, U0 in (("centre", e[0]), ("sum", e[0] + e[1])):
            cs = un(U0) @ un(U0).T; V = {"raw": U0} | {f"unit rms {r}": un(U0) * r * D ** .5 for r in (.2, .4, .8)}
            rec = lambda k, S: R.setdefault((D, src, k), []).append([spearmanr(S[I, Jx], cs[I, Jx])[0], mu(S)[0], mm(S)[0]])
            rec("cosine", cs); rec("raw dot", U0 @ U0.T)
            for v, U in V.items():
                if src == "sum" and v == "raw": continue
                A = full(F_, U.astype(np.float32))
                for j, k in enumerate(("hub mean f=std", "hub mean f=0", "mid hub f=0", "aux agree")): rec(f"{v} | {k}", A[..., j]); 
                if s == 0: q = A[..., 1][I, Jx]; a = A[..., 3][I, Jx]; print("   ", D, src, v, "P(f=0) q10/50/90", np.quantile(q, (.1, .5, .9)).round(3), "aux sd", a.std().round(3), flush=True)
    for k, x in R.items():
        if k[0] == D: x = np.array(x); print(k, "| vs cosine %.3f | usage %.3f | MEN %.3f" % tuple(x.mean(0)), "| usage seeds", x[:, 1].round(3), flush=True)
(OUT / "t3.json").write_text(json.dumps({"|".join(map(str, k)): v for k, v in R.items()}))
