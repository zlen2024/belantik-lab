from lib import *
d, n = dev(); print("dev", d.shape, n.shape, flush=True)
def gains(f, e):
    r = {}
    a = f(e[0][d[:, 0]], e[1][d[:, 1]]); b = f(e[0][d[:, 0]], e[1][n[:, 0]])
    return {k: float(((a[k] > b[k]) + .5 * (a[k] == b[k])).mean() - .5) for k in a}
for D in (24, 48):
    M = D // c; R = {}
    for s in range(3):
        e = emb(D, s)
        for K in (0., 1., 1.5, 2., 3.):
            for m in (1/6, .5):
                f0 = base(M, K, m)
                @jax.jit
                def g(h, x):
                    u = ev(h, x); p = rw.marginals(u + f0, K); o = dict(all=p.mean(-1), end=p[:, 0], mid=p[:, M // 2])
                    o["sumlogR"] = u.sum(-1); o["dot"] = (h * x).sum(-1); o["tanhdot"] = (jnp.tanh(h) * jnp.tanh(x)).sum(-1); return o
                for k, v in gains(g, jnp.asarray(e)).items(): R.setdefault((K, round(m, 2), k), []).append(v)
    for k, v in R.items(): print(D, k, "%.4f" % np.mean(v), np.round(v, 4), flush=True)
t = time.time(); e = emb(24, 0); K = 1.; f0 = base(8, K, 1/6); print("f", f0, rw.field_f(8, K)); h, g = e[0][d[:200, 0]], e[1][d[:200, 1]]
a = np.asarray(hubs(jax.random.key(0), 8, K, f0, h, g, 8192)).astype(float) / 32; p = np.asarray(rw.marginals(ev(h, g) + f0, K)).T
x = a[16:].mean(0); print("bias", (x - p).mean(), "slope", np.polyfit(p.ravel(), x.ravel(), 1)[0], time.time() - t)
sg = np.tile([1, -1], 4); u = ev(h, g, sg); p = np.asarray(rw.marginals(u, K)).T; x = np.asarray(hubs(jax.random.key(1), 8, K, 0., h, g, 8192, sign=sg)).astype(float)[16:].mean(0) / 32
print("signed bias", (x - p).mean(), "slope", np.polyfit(p.ravel(), x.ravel(), 1)[0], "sd p", p.std(), "corr", np.corrcoef(p.ravel(), x.ravel())[0, 1])
