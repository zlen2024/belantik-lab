"""Surrogate (exact shared-error gradient + Gaussian noise), old v1 DEV. Same set-up as surrogate.py with new options.
python sur.py D seed J 'configs json' ; config: [name, mode, on_pos, on_neg, off_pos, off_neg, share, free, [lrs]]
mode med: mediator, inflation 8.2. dir: direct edge, exact inflation from fields, 2 replicas (sites s-a and t-b); on_* = sweeps.
mode rw : host reweights S_off independent samples. share=1: one off chain of the centre word for its 6 pairs (off_pos sweeps)."""
import sys, json, time
import jax, jax.numpy as jnp, numpy as np
import rw
D, seed, J = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]); rw.J = J; K, c, KN, BT, V = .5, 4, 5, 256, 1000; M = D // c
PV = {8: .19, 16: .15, 32: .125, 64: .10}[D] ** 2 * 32
z = np.load("../sgns_spin_v1/runs/data.npz"); fit = z["fit_pairs"]; steps = 600_000 // BT; r = np.random.default_rng([seed, 2])
pos = fit[r.integers(0, len(fit), (steps, BT))]; neg = r.choice(V, (steps, BT, KN), p=z["noise"])
w = jnp.asarray(np.repeat(pos[..., :1], KN + 1, 2).reshape(steps, -1).astype(np.int32)); x = jnp.asarray(np.concatenate([pos[..., 1:], neg], 2).reshape(steps, -1).astype(np.int32))
lab = jnp.tile(jnp.arange(KN + 1) == 0, BT).astype(jnp.float32); sched = jnp.asarray((1 - np.arange(steps) / steps).clip(1e-3), jnp.float32); rw.field_f(M, K); T = np.tanh(J)
sg = lambda x: jax.nn.sigmoid(2 * x)
def step(o, p, a):
    lr, med, vonp, vonn, vofp, vofn, share, vp, rwm = o; w_, x_, s, k = a; h, g = p[0][w_], p[1][x_]; th, tg = jnp.tanh(h), jnp.tanh(g); q = 1 + T * th * tg
    k = jax.random.split(k, 5); P = rw.readout(h, g, K, c) + jnp.sqrt(vp) * jax.random.normal(k[0], lab.shape)
    ms, mt = (th + T * tg) / q, (tg + T * th) / q; von = jnp.where(lab > 0, vonp, vonn)[:, None]; vof = jnp.where(lab > 0, vofp, vofn)[:, None]
    lam = (sg(g + J) - sg(g - J)) * (sg(h + J) - sg(h - J)); infl = jnp.where(med > 0, 8.2, (1 + lam) / (1 - lam) / 2)
    n = lambda k, m, v: jnp.sqrt(v * (1 - m * m).clip(0)) * jax.random.normal(k, m.shape)
    own = n(k[1], th, vof); one = jnp.repeat((jnp.sqrt(vofp * (1 - th * th)) * jax.random.normal(k[2], th.shape))[::KN + 1], KN + 1, 0)
    es = th + jnp.where(share > 0, one, own); et = tg + n(k[3], tg, vof); kk = jax.random.split(k[4], 2)
    ons, ont = ms + n(kk[0], ms, von * infl), mt + n(kk[1], mt, von * infl)
    m2 = th * tg + jnp.sqrt(vof * (1 - (th * tg) ** 2)) * jax.random.normal(kk[0], th.shape); q2 = 1 + T * m2.clip(-1, 1)
    ons, ont = jnp.where(rwm > 0, (es + T * et) / q2, ons), jnp.where(rwm > 0, (et + T * es) / q2, ont)
    e = (P - lab)[:, None]
    return (p[0].at[w_].add(-lr * s * e * (ons - es)), p[1].at[x_].add(-lr * s * e * (ont - et))), None
run = jax.jit(lambda o, p, k: jax.lax.scan(lambda p, a: step(o, p, a), p, (w, x, sched, k))[0])
d, dn = z["dev_pairs"][::2], z["dev_neg"][::2, :10]; sc = jax.jit(lambda h, g: rw.readout(h, g, K, c))
def gain(p):
    f = lambda a, b: np.concatenate([np.asarray(sc(p[0][a[i:i + 20000]], p[1][b[i:i + 20000]])) for i in range(0, len(a), 20000)]); s = f(d[:, 0], d[:, 1]); return float(np.mean([np.mean((s > t) + .5 * (s == t)) for t in (f(d[:, 0], dn[:, k]) for k in range(dn.shape[1]))])) - .5
p0 = tuple(jnp.asarray(a, jnp.float32) for a in np.random.default_rng([seed, 1]).normal(0, .1, (2, V, D)))
def cost(m, a, b, e, f, share, free):   # sampled spin updates per positive (6 pairs), warm-up included
    if m == "exact": return 0
    wu = {"med": 32, "dir": 16, "rw": 0}[m]; on = {"med": 3, "dir": 4, "rw": 0}[m] * D * ((a + wu) + KN * (b + wu))
    return on + (D * e if share else D * (e + KN * f)) + D * (e + KN * f) + 6 * (5 * D + M + 2 * (M - 1)) * (free + 64)
for n, m, a, b, e, f, sh, free, lrs in json.loads(sys.argv[4]):
    ex = m == "exact"; inv = lambda q: 0. if ex or not q else 1 / q; out = {}; t = time.time()
    for lr in lrs:
        p = run((lr, float(m == "med"), inv(a), inv(b), inv(e), inv(f), float(sh), 0. if ex or not free else PV / free, float(m == "rw")), p0, jax.random.split(jax.random.key(1 + seed), steps)); out[lr] = round(gain(p), 4)
    rec = dict(D=D, seed=seed, J=J, name=n, mode=m, on=[a, b], off=[e, f], share=sh, free=free, spin_updates=cost(m, a, b, e, f, sh, free), gain=out, rms_h=round(float(jnp.sqrt((p[0] ** 2).mean())), 2), s=round(time.time() - t))
    print(json.dumps(rec), flush=True); open("../../../.tmp/tracks/A/sur.jsonl", "a").write(json.dumps(rec) + "\n")
