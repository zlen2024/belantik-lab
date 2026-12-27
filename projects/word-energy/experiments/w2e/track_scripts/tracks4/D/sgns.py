"""Dot-product model trained on the same (word, cue, target) triples of training occurrences: s = u_w,k . v + lam * (M cue) . v + b_v. Target table frozen (as in plan section 4), u random start, M learned."""
from rivals import *
import sys; tn = sys.argv[1]; T = dict(spin=E0, pca48=pca)[tn]; c = n(T[Cd]); Tn = jnp.asarray(np.r_[n(T) , np.zeros((1, 48), np.float32)]); IDFj = jnp.asarray(np.r_[IDF, 0.].astype(np.float32)); Cj = jnp.asarray(ctx); g = n(pool(T, CW)); sc = lambda v: per(np.einsum("nd,nkd->nk", v, c))
byp = [np.flatnonzero(pair == i) for i in range(NP)]; same = np.array([np.random.default_rng(i).choice(byp[pair[i]]) for i in range(0)] or [0]); st = np.cumsum([0] + [len(x) for x in byp]); assert (np.diff(pair) >= 0).all()
len_ = (ctx < V).sum(1); ordr = np.argsort(ctx == V, 1, kind="stable"); Cs = np.take_along_axis(ctx, ordr, 1); freq = np.bincount(ctx[ctx < V], minlength=V) ** .75; cdf = np.cumsum(freq / freq.sum())
def batch(r, N=4096):
    i = r.integers(0, len(ctx), N); j = (r.random(N) * len_[i]).astype(int); v = Cs[i, j]; cue = Cs[i].copy(); cue[np.arange(N), j] = V; i2 = st[pair[i]] + (r.random(N) * np.diff(st)[pair[i]]).astype(int); ns = Cs[i2, (r.random(N) * len_[i2]).astype(int)]; nr = np.searchsorted(cdf, r.random((N, 1))).clip(0, V - 1); return i, v, cue, np.c_[ns, nr]
def train(L, two, sd, steps=3000):
    r = np.random.default_rng([sd, 21]); p = dict(u=jnp.asarray(r.normal(0, .1, (NP, 2, 48)), jnp.float32), M=jnp.zeros((48, 48)), b=jnp.zeros(V + 1))
    def loss(p, w, k, v, cue, neg):
        q_ = IDFj[cue]; x = (q_[..., None] * Tn[cue]).sum(1) / jnp.maximum(q_.sum(1), 1e-6)[:, None]; h = p["u"][w, k] + x @ p["M"]; f = lambda t: (Tn[t] @ p["M"] * 0 + Tn[t]); S_ = lambda t: (h * Tn[t]).sum(-1) + p["b"][t]
        return jnp.mean(jax.nn.softplus(-S_(v)) + .5 * (jax.nn.softplus(S_(neg[:, 0])) + jax.nn.softplus(S_(neg[:, 1])))) + 1e-5 * (p["u"] ** 2).sum() / NP
    @jax.jit
    def step(p, m, v2, t, *a):
        g_ = jax.grad(loss)(p, *a); m = jax.tree.map(lambda x, y: .9 * x + .1 * y, m, g_); v2 = jax.tree.map(lambda x, y: .999 * x + .001 * y * y, v2, g_); lr = .02 * (1 - t / steps) + 1e-4
        return jax.tree.map(lambda x, a_, b_: x - lr * (a_ / (1 - .9 ** (t + 1))) / (jnp.sqrt(b_ / (1 - .999 ** (t + 1))) + 1e-8), p, m, v2), m, v2
    z0 = jax.tree.map(jnp.zeros_like, p); m, v2 = z0, z0
    for t in range(steps): i, v, cue, neg = batch(r); p, m, v2 = step(p, m, v2, t, pair[i], (L[i] if two else np.zeros(len(i), int)).astype(np.int32), v, cue, neg)
    return np.asarray(p["u"]), np.asarray(p["M"])
A1, A1n, A2, A2n = [], [], [], []; cl = "pca48"; Gc = pool(pca, ctx); mu = Gc.mean(0); gc = n(pool(pca, CW) - mu)
for sd in range(3):
    L = Q[cl][sd].astype(int); u, M = train(L, False, sd); gM = pool(n(T), CW) @ M; A1n.append(cross({0: sc(u[pid, 0])})[0]); A1.append(cross({l: sc(u[pid, 0] + l * gM) for l in (0, .25, .5, 1, 2, 4)}))
    u, M = train(L, True, sd); gM = pool(n(T), CW) @ M; cen = n(np.stack([[Gc[(pair == i) & (L == k)].mean(0) for k in (0, 1)] for i in range(NP)]) - mu)[pid]; a = (cen * gc[:, None]).sum(-1); A2.append(cross({(be, l): sc(soft(a, be) * u[pid, 0] + (1 - soft(a, be)) * u[pid, 1] + l * gM) for be in BE for l in (0, .25, .5, 1, 2, 4)})); print(sd, A1[-1][1], A2[-1][1], round(time.time() - t0), flush=True)
avg(f"{tn}: SGNS triples, one vector, no context", A1n); avg(f"{tn}: SGNS triples, one vector + context", [x[0] for x in A1]); avg(f"{tn}: SGNS triples, 2 vectors (clusters {cl})", [x[0] for x in A2]); np.savez(H / f"res_sgns_{tn}.npz", **RES)
