"""THRML on the placed chain-of-wheels graphs against closed forms, and autocorrelation of the hubs. No corpus."""
import json
from pathlib import Path
import jax, jax.numpy as jnp, numpy as np
import rw
HERE = Path(__file__).resolve().parent; out = {}; rng = np.random.default_rng(0); T = np.tanh(rw.J)
def tau_of(y):
    z = y - y.mean((0, 1)); v = (z * z).mean(); t = 1.
    for l in range(1, len(y) // 3):
        r = (z[l:] * z[:-l]).mean() / v
        if r < .03: break
        t += 2 * r
    return float(t)
for c, L, K in ((2, 2, .5), (4, 3, .3)):
    for D in (8, 16, 32, 64):
        M = D // c
        if M < 2: continue
        h = rng.normal(0, .8, (1, D)); g = .3 * h + rng.normal(0, .7, (1, D)); chains = 1500
        H, Gm = (jnp.asarray(np.repeat(x, chains, 0), jnp.float32) for x in (h, g))
        res = dict(c=c, L=L, K=K, D=D, spins=len(rw.graph(c, L, M, K)[0]))
        if D <= 16:
            ex = np.asarray(rw.marginals((rw.log_R(H[:1], Gm[:1], c) + rw.field_f(M, K)), K))[0]
            y = np.asarray(jax.jit(lambda k: rw.draw(k, c, L, M, K, H, Gm, None, 200, 100)[:, :, 5 * D:5 * D + M])(jax.random.key(1)), float)
            m = y.mean(0); res["free_y_max_err"] = float(abs(m.mean(0) - ex).max()); res["free_y_max_z"] = float(abs((m.mean(0) - ex) / (m.std(0) / chains ** .5)).max())
            th, tg = np.tanh(h[0]), np.tanh(g[0])
            for y_, nm in ((1, "on"), (-1, "off")):
                jj = T if y_ > 0 else 0.
                x = 2 * np.asarray(jax.jit(lambda k: rw.draw(k, c, L, M, K, H, Gm, y_, 100, 100)[:, :, :2 * D])(jax.random.key(3 + y_)), float) - 1
                ref = np.r_[(th + jj * tg) / (1 + jj * th * tg), (tg + jj * th) / (1 + jj * th * tg)]; m = x.mean(0); se = m.std(0) / chains ** .5
                res[f"{nm}_max_err"] = float(abs(m.mean(0) - ref).max()); res[f"{nm}_max_z"] = float(abs((m.mean(0) - ref) / np.maximum(se, 1e-9)).max())
        h = rng.normal(0, .8, (100, D)); g = .3 * h + rng.normal(0, .7, (100, D))
        y = np.asarray(jax.jit(lambda k: rw.draw(k, c, L, M, K, jnp.asarray(h, jnp.float32), jnp.asarray(g, jnp.float32), None, 200, 400)[:, :, 5 * D:5 * D + M])(jax.random.key(9)), float)
        res["tau"] = tau_of(y); out[f"c{c}_D{D}"] = res; print(res, flush=True)
(HERE / "check_rw.json").write_text(json.dumps(out, indent=1))
