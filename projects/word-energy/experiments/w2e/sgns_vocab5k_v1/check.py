"""THRML integer increments against the exact gradient on V=5,000, D=48 embeddings. python check.py K repeats"""
import sys, json, big as G, rw, eng, jax, jax.numpy as jnp, numpy as np
from pipe import Pairs
K, R = float(sys.argv[1]), int(sys.argv[2]); f = {1.25: "surr_D48_K1.25_J1.0_nb8_S512", 1.: "surr_D48_K1.0_J1.0_nb6_S512", 0.: "surr_D48_K0.0_J1.0_nb6_S512"}[K]; e = np.load(G.H / f"runs/{f}_st-14.0_p4792320_s0.npz")["emb"][0] * 2. ** -14
P = Pairs(G.V); r = np.random.default_rng(5); n = 768; q = P.draw(r, n); lab = (np.arange(n) % 2 == 0).astype(np.float32); x = np.where(lab == 1, q[:, 1], P.negatives(r, n)); h, g = jnp.asarray(e[0][q[:, 0]], jnp.float32), jnp.asarray(e[1][x], jnp.float32); lab = jnp.asarray(lab); rw.field_f(16, K)
ex = -np.concatenate(rw.own_grad(K, 3)(None, h, g, lab), 1); Py = np.asarray(rw.marginals(rw.log_R(h, g, 3) + rw.field_f(16, K), K)); c0 = Py - Py.mean()
with eng.patched(True, True): u = jax.jit(lambda k: G.increments(k, h, g, lab, K, 512)); q = [[np.asarray(a) for a in u(k)] for k in jax.random.split(jax.random.key(11), R)]
d = np.array([a for a, _ in q]) / 512 / G.READS; b = np.array([a for _, a in q]) / G.READS; m = lambda v: [round(float(v.mean()), 4), round(float(v.std(ddof=1) / R ** .5), 4)]
print(json.dumps(dict(K=K, D=48, grad_slope=m((d * ex).sum((1, 2)) / (ex ** 2).sum()), P_bias=m((b - Py).mean((1, 2))), P_slope=m((b * c0).sum((1, 2)) / (c0 ** 2).sum()), noise_over_signal=round(float(((d - ex) ** 2).mean() ** .5 / (ex ** 2).mean() ** .5), 3), hub_noise_vs_indep=round(float(((b - Py) ** 2).mean() / (Py * (1 - Py) / G.READS).mean()), 2))))
