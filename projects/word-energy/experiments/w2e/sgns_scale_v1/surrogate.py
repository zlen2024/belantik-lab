"""Diagnosis on the OLD v1 DEV: exact shared-error gradient + Gaussian noise of the size a sample schedule gives.
python surrogate.py D J infl_on  -> gain for several (S_on, S_off, S_free) and lr. Not spin training."""
import sys, json
import jax, jax.numpy as jnp, numpy as np
import rw
D, J, IN = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]); rw.J = J; K, c, KN, BT, V = .5, 4, 5, 256, 1000; M = D // c
PV = {8: .19, 16: .15, 32: .125, 64: .10}[D] ** 2 * 32       # measured variance of P-bar times samples
z = np.load("../sgns_spin_v1/runs/data.npz"); fit = z["fit_pairs"]; steps = 600_000 // BT; r = np.random.default_rng([0, 2])
pos = fit[r.integers(0, len(fit), (steps, BT))]; neg = r.choice(V, (steps, BT, KN), p=z["noise"])
w = jnp.asarray(np.repeat(pos[..., :1], KN + 1, 2).reshape(steps, -1)); x = jnp.asarray(np.concatenate([pos[..., 1:], neg], 2).reshape(steps, -1))
lab = jnp.tile(jnp.arange(KN + 1) == 0, BT).astype(jnp.float32); sched = jnp.asarray((1 - np.arange(steps) / steps).clip(1e-3), jnp.float32); f0 = rw.field_f(M, K); T = np.tanh(J)
def step(o, p, a):
    lr, von, voff, vp = o; w_, x_, s, k = a; h, g = p[0][w_], p[1][x_]; th, tg = jnp.tanh(h), jnp.tanh(g); q = 1 + T * th * tg
    k = jax.random.split(k, 3); P = rw.readout(h, g, K, c) + jnp.sqrt(vp) * jax.random.normal(k[0], lab.shape)
    ms, mt = (th + T * tg) / q, (tg + T * th) / q; e = jnp.concatenate
    n = lambda k, m, v: jnp.sqrt(v * (1 - m * m).clip(0)) * jax.random.normal(k, m.shape)
    on, off = e([ms, mt], 1), e([th, tg], 1); d = (P - lab)[:, None] * (on + n(k[1], on, von) - off - n(k[2], off, voff))
    return (p[0].at[w_].add(-lr * s * d[:, :D]), p[1].at[x_].add(-lr * s * d[:, D:])), None
run = jax.jit(lambda o, p, k: jax.lax.scan(lambda p, a: step(o, p, a), p, (w, x, sched, k))[0])
d, dn = z["dev_pairs"][::2], z["dev_neg"][::2, :10]; sc = jax.jit(lambda h, g: rw.readout(h, g, K, c))
def gain(p):
    f = lambda a, b: np.asarray(sc(p[0][a], p[1][b])); s = f(d[:, 0], d[:, 1]); return float(np.mean([np.mean((s > t) + .5 * (s == t)) for t in (f(d[:, 0], dn[:, k]) for k in range(dn.shape[1]))])) - .5
p0 = tuple(jnp.asarray(a, jnp.float32) for a in np.random.default_rng([0, 1]).normal(0, .1, (2, V, D)))
for S in (None, (128, 32, 32), (256, 64, 64), (512, 128, 64)):
    o = (0., 0., 0.) if S is None else (IN / S[0], 1 / S[1], PV / S[2])
    print("D", D, "J", J, S, {lr: round(gain(run((lr, *o), p0, jax.random.split(jax.random.key(1), steps))), 4) for lr in ((.1, .2, .4) if J == 1 else (.2, .4, .8))}, flush=True)
