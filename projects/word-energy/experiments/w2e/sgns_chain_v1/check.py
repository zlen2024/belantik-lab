"""Certificate, and G5 for the chain-only gradient on embeddings trained here for 100k positives (exact own rule, K=1). FIT and OLD v1 DEV only."""
import json, chain as C, rw, graphs as G, jax, jax.numpy as jnp, numpy as np
c, L = C.c, C.L
for D in (24, 48, 258):
    names, E, w, col, S = rw.graph(c, L, D // c, 1.); deg = np.bincount(E.ravel()); cert = G.certificate([S[i] for i in range(len(names))], {G.edge(S[u], S[v]) for u, v in E}); print("D", D, "spin", len(names), "edge", len(E), "degree", deg.min(), round(deg.mean(), 2), deg.max(), "two-colour", bool((col[E[:, 0]] != col[E[:, 1]]).all()), "box", cert["spans"], flush=True)
z = np.load("../sgns_scale_v1/runs/data.npz"); o = np.load("../sgns_spin_v1/runs/data.npz"); D = 24; M = D // c
e = C.train(z["fit_pairs"], z["noise"], [(0, .28)], D, "own", positives=200_000, log=lambda *a, **k: 0)[0][0]; r = np.random.default_rng(3); N = 384
i = r.integers(0, len(o["dev_pairs"]), N); w, x = o["dev_pairs"][i].T.copy(); neg = r.random(N) < 5 / 6; x[neg] = r.choice(1000, neg.sum(), p=o["noise"]); h, g = jnp.asarray(e[0][w]), jnp.asarray(e[1][x]); lab = jnp.asarray(~neg, jnp.float32)
ex = np.concatenate(rw.own_grad(1., c)(None, h, g, lab), 1); P = np.asarray(rw.marginals(rw.log_R(h, g, c) + rw.field_f(M, 1.), 1.))
m = lambda v: [round(float(np.mean(v)), 4), round(float(np.std(v, ddof=1) / len(v) ** .5), 4)]
for sf, wf in ((512, 256), (384, 192), (1024, 256)):
    s = dict(C.SCHED, S_free=sf, warm_free=wf); f = jax.jit(C.sampled_own(1., **s)); H = jax.jit(lambda k: C.hub_probs(k, M, 1., h, g, wf, sf)); q = np.stack([np.concatenate(f(jax.random.key(a), h, g, lab), 1) for a in range(12)]); p = np.stack([np.asarray(H(jax.random.key(50 + a))) for a in range(12)])
    print("free", sf, "warm", wf, "slope", m((q * ex).sum((1, 2)) / (ex ** 2).sum()), "noise/signal", round(float((((q - ex) ** 2).mean() / (ex ** 2).mean()) ** .5), 3), "P bias", m((p - P).mean((1, 2))), "P noise", round(float(((p - P) ** 2).mean() ** .5), 3), flush=True)
