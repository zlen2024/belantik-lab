"""Surrogate optimiser bench. python opt.py configs.json out.jsonl
Exact shared-error gradient (or Word2Vec) + Gaussian noise of THRML size. Every config: dict, see DEF. All hyperparameters are traced: one compile per (D, batch, arm kind)."""
import sys, json, time, functools
import jax, jax.numpy as jnp, numpy as np
import rw
DEF = dict(D=8, arm="smp", S=(512, 128, 64), lr=.4, seed=0, batch=256, K=.5, shape="lin", shapep=1., grow=0., mom=0., ada=0., adac=0, a0=1., wd=0., clip=0., freq=0., init=.1, alloc=0, warm=0., pairs=600_000, nk=0)
KN, V, c, T = 5, 1000, 4, np.tanh(1.); IN = 8.6
PSD = {8: .11 * 128 ** .5, 32: .125 * 32 ** .5}          # sd(P-bar) * sqrt(S)
AV = {"last": None, "t75": .75, "t50": .5, "t25": .25, "ema02": -.02, "ema05": -.05, "ema10": -.10}
z = np.load("../sgns_spin_v1/runs/data.npz"); fit, noise = z["fit_pairs"], z["noise"]
dv = [(z["dev_pairs"][i::2], z["dev_neg"][i::2, :10]) for i in (0, 1)]; cnt = [np.bincount(fit[:, i], minlength=V) / len(fit) * V for i in (0, 1)]

@functools.lru_cache(2)
def data(seed, batch, pairs):
    n = pairs // 256; r = np.random.default_rng([seed, 2]); pos = fit[r.integers(0, len(fit), (n, 256))]; neg = r.choice(V, (n, 256, KN), p=noise)   # identical pairs for every batch size
    if batch != 256:
        m = n * 256 // batch; pos = pos.reshape(-1, 2)[:m * batch].reshape(m, batch, 2); neg = neg.reshape(-1, KN)[:m * batch].reshape(m, batch, KN)
    m = len(pos); return (jnp.asarray(np.repeat(pos[..., :1], KN + 1, 2).reshape(m, -1).astype(np.int32)), jnp.asarray(np.concatenate([pos[..., 1:], neg], 2).reshape(m, -1).astype(np.int32)))

@functools.lru_cache(None)
def runner(D, batch, kind, K):
    M = D // c; rw.field_f(M, K); lab = jnp.tile(jnp.arange(KN + 1) == 0, batch).astype(jnp.float32); nav = len(AV)
    def step(st, a, o):
        p, m, A, avg = st; w_, x_, lr, g, wa, k = a; h, q_ = p[0][w_], p[1][x_]
        if kind == "w2v":
            r = (jax.nn.sigmoid((h * q_).sum(-1) - np.log(5)) - lab)[:, None]; dh, dg = r * q_, r * h
        else:
            th, tg = jnp.tanh(h), jnp.tanh(q_); q = 1 + T * th * tg; P = rw.readout(h, q_, K, c); ms, mt = (th + T * tg) / q, (tg + T * th) / q
            on, off = jnp.concatenate([ms, mt], 1), jnp.concatenate([th, tg], 1)
            if kind == "smp":
                k = jax.random.split(k, 2); al = jnp.where(lab > 0, o["apos"], o["aneg"])      # relative clamped samples for positives / negatives
                var = (o["von"] * (1 - on * on).clip(0) + o["voff"] * (1 - off * off).clip(0)) / (g * al)[:, None]          # noise of (on - off): one normal, summed variance
                P = P + jnp.sqrt(o["vp"] / g) * jax.random.normal(k[0], P.shape); on = on + jnp.sqrt(var) * jax.random.normal(k[1], on.shape)
            d = (P - lab)[:, None] * (on - off); d = d * jnp.minimum(1., o["clip"] / (jnp.linalg.norm(d, axis=1, keepdims=True) + 1e-9)); dh, dg = d[:, :D], d[:, D:]
        G = jnp.stack([jnp.zeros((V, D)).at[w_].add(dh), jnp.zeros((V, D)).at[x_].add(dg)])
        G2 = G * G; A = A + jnp.where(o["adac"] > 0, G2, G2.mean(-1, keepdims=True)); G = G / (o["a0"] + A) ** o["ada"] * o["fr"]
        m = o["mom"] * m + (1 - o["mom"]) * G; p = p * (1 - lr * o["wd"]) - lr * m
        return (p, m, A, avg + wa[:, None, None, None] * (p - avg)), None
    f = jax.jit(lambda p, xs, o: jax.lax.scan(lambda s, a: step(s, a, o), (p, p * 0, p * 0, jnp.repeat(p[None], nav, 0)), xs)[0][3])
    sc = jax.jit((lambda h, g: (h * g).sum(-1)) if kind == "w2v" else (lambda h, g: rw.readout(h, g, K, c)))
    return f, sc

def gain(sc, p, d, dn):
    s = np.asarray(sc(p[0][d[:, 0]], p[1][d[:, 1]])); return float(np.mean([np.mean((s > t) + .5 * (s == t)) for t in (np.asarray(sc(p[0][d[:, 0]], p[1][dn[:, k]])) for k in range(dn.shape[1]))])) - .5

def one(cf):
    o = {**DEF, **cf}; D = o["D"]; w, x = data(o["seed"], o["batch"], o["pairs"]); n = len(w); u = np.arange(n) / n
    s = {"lin": (1 - u) ** o["shapep"], "const": np.ones(n), "cos": .5 * (1 + np.cos(np.pi * u)), "floor": 1 - (1 - o["shapep"]) * u}[o["shape"]].clip(1e-3)
    if o["warm"]: s = s * np.minimum(1, (u + 1 / n) / o["warm"])
    g = (1 + o["grow"] * (2 * u - 1)) if abs(o["grow"]) <= 1 else (np.arange(n) + 1.) ** (o["grow"] - 1); g = np.maximum(g, .1); g = g / g.mean()       # samples multiplier, mean 1 = equal cost
    wa = np.stack([np.ones(n) if a is None else np.where(u >= a, 1 / np.maximum(np.arange(n) - int(np.ceil(a * n)) + 1, 1), 1.) if a > 0 else np.maximum(1 / np.arange(1, n + 1), 1 / (-a * n)) for a in AV.values()], 1)
    S = o["S"]; ap = o["alloc"] or 1.; H = dict(von=IN / S[0], voff=1 / S[1], vp=PSD[D] ** 2 / S[2], apos=ap, aneg=(6 - ap) / 5, clip=o["clip"] or 1e9, ada=o["ada"], adac=o["adac"], a0=o["a0"], mom=o["mom"], wd=o["wd"])
    H = {k: jnp.float32(v) for k, v in H.items()}; H["fr"] = jnp.asarray(np.stack([np.maximum(q, .05) ** -o["freq"] for q in cnt])[..., None], jnp.float32)
    f, sc = runner(D, o["batch"], o["arm"], o["K"]); p = jnp.asarray(np.random.default_rng([o["seed"], 1]).normal(0, o["init"], (2, V, D)), jnp.float32)
    av = f(p, (w, x, jnp.asarray(o["lr"] * s, jnp.float32), jnp.asarray(g, jnp.float32), jnp.asarray(wa, jnp.float32), jax.random.split(jax.random.key(1 + o["seed"] + 100 * o["nk"], impl="unsafe_rbg"), n)), H)
    want = cf.get("av", list(AV)); return {a: [round(gain(sc, av[list(AV).index(a)], *q), 5) for q in dv] for a in want}, round(float((av[0] ** 2).mean() ** .5), 3)

if __name__ == "__main__":
    out = sys.argv[2]
    try: done = {json.dumps(json.loads(l)["cf"], sort_keys=True) for l in open(out)}
    except FileNotFoundError: done = set()
    t = time.time()
    for cf in json.load(open(sys.argv[1])):
        if json.dumps(cf, sort_keys=True) in done: continue
        if time.time() - t > 270: print("TIME"); break
        r, rms = one(cf); open(out, "a").write(json.dumps(dict(cf=cf, r=r, rms=rms)) + "\n"); print(round(time.time() - t), {k: v for k, v in cf.items() if k != "av"}, {k: v[0] for k, v in r.items()}, rms, flush=True)
