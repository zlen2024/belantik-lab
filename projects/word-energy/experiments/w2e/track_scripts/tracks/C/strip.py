"""Any D: hubs on a strip of width w (w=1 chain, 2 ladder, 4 open grid), exact by row-to-row transfer. Exact learning, then hub tau on the full graph.
python strip.py w K L rule lr "D1,D2" sweeps"""
import sys, json, time, itertools
import jax, jax.numpy as jnp, numpy as np
from jax.scipy.special import logsumexp
from scipy.optimize import brentq
import learn as T, tau as X, rw
w_, K, L, rule, lr, Ds, sw = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), sys.argv[4], float(sys.argv[5]), [int(a) for a in sys.argv[6].split(",")], int(sys.argv[7]); c = 4
S = np.array(list(itertools.product((0, 1), repeat=w_)), np.float32); s = 2 * S - 1; intra = K * (s[:, 1:] * s[:, :-1] - 1).sum(1); W = K * ((s[:, None] * s[None]).sum(-1) - w_)
def logZ(u, xp=jnp):                                   # u (N, M)
    r = u.reshape(u.shape[0], -1, w_) @ S.T + intra; v = r[:, 0]
    for a in range(1, r.shape[1]): v = logsumexp(v[:, :, None] + W, axis=1) + r[:, a]
    return logsumexp(v, axis=-1)
marg = jax.grad(lambda u: logZ(u).sum())
T.edges0 = T.edges
def edges(t, M):
    n = M // w_; return [(a * w_ + i, a * w_ + i + 1) for a in range(n) for i in range(w_ - 1)] + [(a * w_ + i, a * w_ + w_ + i) for a in range(n - 1) for i in range(w_)]
T.edges = edges
def model(D, c, topo, K_, extra):
    M = D // c; m = jax.jit(lambda f: marg(jnp.full((1, M), f)).mean()); f = brentq(lambda f: float(m(f)) - 1 / 6, -8, 3, xtol=1e-4); return M, None, None, f
for D in Ds:
    t = time.time(); M, _, _, f = model(D, c, "", K, ""); wd, x, p0, steps = T.data(0, D); sched = jnp.asarray((1 - np.arange(steps) / steps).clip(1e-3), jnp.float32); R = lambda h, g: rw.log_R(h, g, c)
    def st(p, a):
        w1, x1, s1 = a; u, vjp = jax.vjp(R, p[0][w1], p[1][x1]); P = marg(u + f); r = jnp.repeat(P.mean(-1, keepdims=True), M, 1) if rule == "pool" else P
        dh, dg = vjp((r - T.lab[:, None]).astype(u.dtype)); return jnp.stack([p[0].at[w1].add(-lr * s1 * dh), p[1].at[x1].add(-lr * s1 * dg)]), None
    p = np.asarray(jax.jit(lambda p: jax.lax.scan(st, p, (wd, x, sched))[0])(p0)); sc = jax.jit(lambda h, g: marg(R(h, g) + f).mean(-1))
    ff = lambda a, b: np.concatenate([np.asarray(sc(p[0][a[i:i + 20000]], p[1][b[i:i + 20000]])) for i in range(0, len(a), 20000)])
    q = ff(T.d[:, 0], T.d[:, 1]); gain = float(np.mean([((q > z) + .5 * (q == z)).mean() for z in (ff(T.d[:, 0], T.dn[:, k]) for k in range(5))])) - .5; tt = time.time() - t
    T.model = lambda D, c, topo, K, extra: (M, jnp.eye(M), lambda h, g: jnp.log(jnp.clip(marg(R(h, g) + f), 1e-9)), f)   # only f is used below; ex is not meaningful here
    r = X.measure(p, c, "strip", K, L, sw, N=64); r = {k: r[k] for k in ("D", "spins", "edges", "degree", "tau_hub", "tau_Pbar", "noise_32", "sweeps")}; r.pop("noise_32"); r.update(w=w_, K=K, L=L, rule=rule, lr=lr, gain=round(gain, 4), seed=0)
    print(json.dumps(r), f"train {tt:.0f}s all {time.time()-t:.0f}s", flush=True); open("../../../.tmp/tracks/C/strip.jsonl", "a").write(json.dumps(r) + "\n")
