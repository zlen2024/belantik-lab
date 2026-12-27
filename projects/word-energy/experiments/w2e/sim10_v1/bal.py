"""Balanced gate: y=+1 couples s and t with +J, y=-1 with -J, on the unchanged 8-edge gadget. gate(J) = fixed couplings, solved exactly."""
import sys, itertools; from functools import lru_cache; from pathlib import Path
H = Path(__file__).resolve().parent; sys.path[:0] = [str(H.parent / "sim9_v2"), str(H.parent / "sim9_v1")]
import sim, lut, numpy as np, jax, jax.numpy as jnp; from sim import rw, c, R; from scipy.optimize import least_squares
AL = {.5: 1.2, .75: 1.2, 1.: 1.6}
@lru_cache(None)
def gate(J):
    S = np.array(list(itertools.product((1, -1), repeat=3))); y, s, t = S.T; lc = lambda x: np.logaddexp(x, -x) - np.log(2); al = AL[J]
    def f(q): ay, a0, e, yb = q; w = lc(al * (s + t) + ay * y + a0) + lc(al * (s + t) - ay * y - a0) + lc(e * (s - t)) + yb * y; return w - w.mean() - J * S.prod(1)
    z = [least_squares(f, np.random.default_rng(r).normal(0, 1.5, 4), xtol=1e-15, ftol=1e-15) for r in range(20)]; z = min((q for q in z if q.cost < 1e-20), key=lambda q: abs(q.x).max()); return dict(al=al, **dict(zip(("ay", "a0", "e", "yb"), map(float, z.x))))
def log_R(h, g, t): x = t * jnp.tanh(h) * jnp.tanh(g); x = jnp.log1p(x) - jnp.log1p(-x); return x.reshape(*x.shape[:-1], -1, c).sum(-1)
GX, GY = jnp.asarray(lut.x, jnp.float32), jnp.asarray(lut.gx, jnp.float32)
def make(J, gain=1.):
    """K = 0 hub mean -> fixed host lookup (evidence multiplied by gain), exact moments"""
    t0 = float(np.tanh(J))
    def up(key, h, g, y, K, S):
        p = jax.nn.sigmoid(log_R(h, g, t0) + lut.f0).mean(1); P = jnp.interp(gain * (jnp.log(p) - jnp.log1p(-p) - lut.f0), GX, GY); a, b = jnp.tanh(h), jnp.tanh(g); r = (P - y / R)[:, None]; z = 1 - (t0 * a * b) ** 2
        return -jnp.concatenate([r * 2 * t0 * b * (1 - a * a) / z, r * 2 * t0 * a * (1 - b * b) / z], 1)
    return up
for J in AL:
    for gain in (.5, 1., 2.): sim.EXACT[f"bal{J}_{gain}"] = make(J, gain)
def weights(J):
    q = gate(J); return {"a": {"s": q["al"], "t": q["al"], "y": q["ay"]}, "b": {"s": q["al"], "t": q["al"], "y": -q["ay"]}, "c": {"s": q["e"], "t": -q["e"]}}
if __name__ == "__main__":                      # brute force one real wheel (16 spins) from the placed graph against the formulas
    r = np.random.default_rng(0); N, E, _, _, _ = rw.graph(3, 2, 32, 0.); keep = [i for i, n in enumerate(N) if n == "y0" or (n[0] in "stabc" and int(n[1:]) < 3)]; at = {i: k for k, i in enumerate(keep)}; X = np.array(list(itertools.product((1., -1.), repeat=16)))
    for J in AL:
        W, q = weights(J), gate(J); h, g = r.normal(0, .8, (2, 3)); f = np.array([h[int(N[i][1:])] if N[i][0] == "s" else g[int(N[i][1:])] if N[i][0] == "t" else {"a": q["a0"], "b": -q["a0"], "c": 0, "y": lut.f0 / 2 + 3 * q["yb"]}[N[i][0]] for i in keep]); e = X @ f
        for u, v in E:
            if u in at and v in at: e = e + W[N[u][0]][N[v][0]] * X[:, at[u]] * X[:, at[v]]
        p = np.exp(e - e.max()); p /= p.sum(); y = X[:, [k for k, i in enumerate(keep) if N[i] == "y0"][0]] > 0; s0 = X[:, [k for k, i in enumerate(keep) if N[i] == "s0"][0]]
        P = p[y].sum(); F = float(jax.nn.sigmoid(log_R(jnp.array(h[None]), jnp.array(g[None]), np.tanh(J)) + lut.f0)[0, 0]); d = (p * s0)[y].sum() / P - (p * s0)[~y].sum() / (1 - P); a, b, t = np.tanh(h[0]), np.tanh(g[0]), np.tanh(J); D = 2 * t * b * (1 - a * a) / (1 - (t * a * b) ** 2)
        print(J, {k: round(v, 4) for k, v in q.items()}, "P(y) err %.1e, moment difference err %.1e" % (abs(P - F), abs(d - D))); assert abs(P - F) < 1e-5 and abs(d - D) < 1e-5
