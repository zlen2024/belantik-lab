"""Bounded training for Word2Vec and the exact own-hub-error arm at any V. Same data order, negatives, init rule and lr schedule as chain.train; only the data source, V and batch are free.
python fit.py V D positives(k) arm lr,lr seed,seed [batch] [articles]"""
import json, sys, time
from pathlib import Path
H = Path(__file__).resolve().parent; R = H.parents[2]; sys.path[:0] = [str(H), str(R / "experiments/w2e/sgns_chain_v1"), str(R / "experiments/w2e/sgns_scale_v1")]
import jax, jax.numpy as jnp, numpy as np
import blocks as B, rw
from pipe import Pairs, dev_set
c, K, NEG = 3, 1., 5            # fitk.py: arm "own" with K = K1.5 etc. via specs like own@1.5, or pooled@.5 (host averages hubs)



def run(P, V, D, arm, configs, positives, batch=256, listed=None):
    steps = positives // batch; C = len(configs); seeds = sorted({s for s, _ in configs}); rg = {s: np.random.default_rng([s, 2]) for s in seeds}
    p = [np.concatenate([np.random.default_rng([s, 1]).normal(0, .1, (2, V, D)).astype(np.float32)[i] for s, _ in configs]) for i in (0, 1)]; p = tuple(map(jnp.asarray, p))
    label = jnp.tile(jnp.arange(NEG + 1) == 0, batch * C).astype(jnp.float32); rw.J = 1.
    if arm == "own": rw.field_f(D // c, K)
    grad = B.w2v_grad(B.OFFSET) if arm == "w2v" else (rw.pooled_grad if POOL else rw.own_grad)(K, c); lr0 = np.array([l for _, l in configs]); off = (np.arange(C) * V)[None, :, None]
    def step(p, a):
        w, x, l = a; dh, dg = grad(None, p[0][w], p[1][x], label); l = jnp.repeat(l, batch * (NEG + 1))[:, None]
        return (p[0].at[w].add(-l * dh), p[1].at[x].add(-l * dg)), None
    chunk = jax.jit(lambda p, a: jax.lax.scan(step, p, a)[0], donate_argnums=0); n = max(1, min(steps, 51_200 // batch)); upd = np.zeros((2, V), np.int64); t = time.time()
    if listed is not None: LP = {s: (listed[0][(r := np.random.default_rng([s, 2])).integers(0, len(listed[0]), (steps, batch))], r.choice(V, (steps, batch, NEG), p=listed[1])) for s in seeds}
    for a in range(0, steps, n):
        e = min(a + n, steps); m = e - a; WX = {}
        for s in seeds:
            if listed is not None: q, neg = LP[s][0][a:e], LP[s][1][a:e]
            else: q = P.draw(rg[s], m * batch).reshape(m, batch, 2); neg = P.negatives(rg[s], (m, batch, NEG))
            WX[s] = (np.repeat(q[..., :1], NEG + 1, 2).reshape(m, -1), np.concatenate([q[..., 1:], neg], 2).reshape(m, -1))
        s0 = seeds[0]; upd[0] += np.bincount(WX[s0][0][:, ::NEG + 1].ravel(), minlength=V); upd[1] += np.bincount(WX[s0][1].ravel(), minlength=V)
        w, x = [(np.stack([WX[s][i] for s, _ in configs], 1) + off).reshape(m, -1).astype(np.int32) for i in (0, 1)]
        l = lr0[None] * (1 - np.arange(a, e) / steps).clip(1e-3)[:, None]; p = jax.block_until_ready(chunk(p, (w, x, jnp.asarray(l, jnp.float32))))
    return np.stack([np.asarray(q).reshape(C, V, D) for q in p], 1), upd, time.time() - t


def score(e, arm, d, neg, doc, V, D):
    """per-positive AUC contribution against its own negatives, then means by centre rank and by article"""
    f = jax.jit(lambda a, b: (a * b).sum(1) if arm == "w2v" else rw.marginals(rw.log_R(a, b, c) + rw.field_f(D // c, K), K).mean(1))
    if arm == "own": rw.field_f(D // c, K)
    s = np.asarray(f(e[0][d[:, 0]], e[1][d[:, 1]])); u = np.zeros(len(d))
    for k in range(neg.shape[1]): t = np.asarray(f(e[0][d[:, 0]], e[1][neg[:, k]])); u += (s > t) + .5 * (s == t)
    return u / neg.shape[1] - .5


def bins(u, d, V):
    r = {}
    for lo, hi in ((0, 1000), (1000, 5000), (5000, 10000), (10000, 30000)):
        if lo < V: m = (d[:, 0] >= lo) & (d[:, 0] < hi); r[f"{lo}-{hi}"] = [round(float(u[m].mean()), 5), int(m.sum())]
    return r


if __name__ == "__main__":
    T = time.time(); (H / "res").mkdir(exist_ok=True)
    for spec in " ".join(sys.argv[1:]).split("+"):              # several specs, separated by "+", run one after another; none starts after 170 s
        if time.time() - T > 170: print("NOT RUN", spec, flush=True); continue
        a = spec.split(); arm0, _, k_ = a[3].partition("@"); K = float(k_ or 1); POOL = arm0 == "pooled"; tag = a[3]; a[3] = "w2v" if arm0 == "w2v" else "own"; V, D, pos, arm = int(a[0]), int(a[1]), int(float(a[2]) * 1000), a[3]; cf = [(int(s), float(l)) for l in a[4].split(",") for s in a[5].split(",")]; batch = int(a[6]) if len(a) > 6 else 256; art = int(a[7]) if len(a) > 7 and a[7] != "0" else None
        P = Pairs(V, art); E, upd, sec = run(P, V, D, arm, cf, pos, batch); d, neg, doc = dev_set(V)
        for (s, l), e in zip(cf, E):
            u = score(e, arm, d, neg, doc, V, D); g = float(u.mean()); o = dict(V=V, D=D, positives=pos, arm=tag, lr=l, seed=s, batch=batch, articles=P.n, gain=round(g, 5), bins=bins(u, d, V), centre_updates=dict(zip(("p1", "p10", "median"), np.percentile(upd[0], (1, 10, 50)).tolist())), never=int((upd[0] == 0).sum()), sec=round(sec, 1), max_abs=float(np.abs(e).max()))
            open(H / "results_k.jsonl", "a").write(json.dumps(o) + "\n"); np.save(H / f"res/{V}_{D}_{pos}_{tag}_{l}_{s}_{batch}_{P.n}.npy", u.astype(np.float16)); print(V, D, pos, tag, l, s, batch, P.n, f"{g:.4f}", {k: v[0] for k, v in o["bins"].items()}, o["centre_updates"], f"{sec:.0f}s", flush=True)
