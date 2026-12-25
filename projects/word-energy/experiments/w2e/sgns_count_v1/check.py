"""Unbiasedness of the integer increments against the exact gradient (THRML samples). python check.py K warm repeats"""
import sys, json, onebit as O, rw, eng, jax, jax.numpy as jnp, numpy as np
K, warm, R = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); X = O.H.parent; e = np.load(X / "sgns_chain_v1/runs/many/sampled_D24_K1.0_J1.0_lr.4_s012.npz")["emb"][0]; z = np.load(X / "sgns_scale_v1/runs/data.npz"); r = np.random.default_rng(5); n = 512
P = z["fit_pairs"][r.integers(0, len(z["fit_pairs"]), n)]; lab = (np.arange(n) % 2 == 0).astype(np.float32); x = np.where(lab == 1, P[:, 1], r.choice(1000, n, p=z["noise"])); h, g = jnp.asarray(e[0][P[:, 0]]), jnp.asarray(e[1][x]); lab = jnp.asarray(lab); rw.field_f(8, K)
dh, dg = rw.own_grad(K, 3)(None, h, g, lab); ex = -np.concatenate([dh, dg], 1); Py = np.asarray(rw.marginals(rw.log_R(h, g, 3) + rw.field_f(8, K), K))
for S in (128, 8):
    with eng.patched(True, True): f = jax.jit(lambda k: O.increments(k, h, g, lab, K, S, warm)); q = [f(k) for k in jax.random.split(jax.random.key(S), R)]
    d = np.array([np.asarray(a) for a, _ in q]) / S; b = np.array([np.asarray(a) for _, a in q]); sl = (d * ex).sum((1, 2)) / (ex ** 2).sum(); m = b.mean(0); bp = (b * (Py - Py.mean())).sum((1, 2)) / ((Py - Py.mean()) ** 2).sum()
    print(json.dumps(dict(K=K, warm=warm, S=S, integer=bool(np.issubdtype(np.asarray(q[0][0]).dtype, np.integer)), grad_slope=[round(float(sl.mean()), 4), round(float(sl.std(ddof=1) / R ** .5), 4)], P_bias=[round(float((m - Py).mean()), 4), round(float((b - Py).mean((1, 2)).std(ddof=1) / R ** .5), 4)], P_slope=[round(float(bp.mean()), 3), round(float(bp.std(ddof=1) / R ** .5), 3)], nonzero=round(float((d != 0).mean()), 3))), flush=True)
