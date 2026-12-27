"""Exact learning (full enumeration of hub states) for any hub topology. OLD v1 DEV only.
python learn.py D c seeds "topo:K:rule:extra,..." lrs     rule: pool (host mean error) | own (-log P(all y=l)) | marg (-sum_b log P(y_b=l))
extra '' or 'ovJ1' = overlapping wheels: dimension d sits on hub b and on the next hub of the ring/chain; coupling J1 when only one of the two is +1."""
import sys, json, time, itertools
import jax, jax.numpy as jnp, numpy as np
from jax.scipy.special import logsumexp
from scipy.optimize import brentq
OUT = "../../../.tmp/tracks/C/learn.jsonl"; KN, BT, V, J = 5, 256, 1000, 1.
def edges(t, M):
    if t == "chain": return [(i, i + 1) for i in range(M - 1)]
    if t == "ring": return [(i, (i + 1) % M) for i in range(M)] if M > 2 else [(0, 1)]
    if t in ("ladder", "tube4"):                     # rows of 2 / of 4 (closed); long axis open
        w = 2 if t == "ladder" else 4; n = M // w; E = []
        for a in range(n):
            E += [(a * w + i, a * w + (i + 1) % w) for i in range(w if w > 2 else 1)]
            if a < n - 1: E += [(a * w + i, a * w + w + i) for i in range(w)]
        return E
    if t == "k2":                                     # chain with next pairs doubled: complete bipartite layers of width 2
        return [(2 * a + i, 2 * a + 2 + j) for a in range(M // 2 - 1) for i in (0, 1) for j in (0, 1)]
    if t == "bip3": return [(i, j) for i in range(M) for j in range(i + 1, M) if (j - i) in (1, 3)]
    if t == "full": return list(itertools.combinations(range(M), 2))
    raise ValueError(t)
z = np.load("../sgns_spin_v1/runs/data.npz"); d, dn = z["dev_pairs"][::2], z["dev_neg"][::2, :10]; fit, noise = z["fit_pairs"], z["noise"]
def data(seed, D):
    steps = 600_000 // BT; r = np.random.default_rng([seed, 2]); pos = fit[r.integers(0, len(fit), (steps, BT))]; neg = r.choice(V, (steps, BT, KN), p=noise)
    w = np.repeat(pos[..., :1], KN + 1, 2).reshape(steps, -1).astype(np.int32); x = np.concatenate([pos[..., 1:], neg], 2).reshape(steps, -1).astype(np.int32)
    return jnp.asarray(w), jnp.asarray(x), jnp.asarray(np.random.default_rng([seed, 1]).normal(0, .1, (2, V, D)).astype(np.float32)), steps
lab = jnp.tile(jnp.arange(KN + 1) == 0, BT).astype(jnp.float32)
def model(D, c, topo, K, extra):
    M = D // c; Y = np.array(list(itertools.product((0, 1), repeat=M)), np.float32); E = np.array(edges(topo, M)).reshape(-1, 2); s = 2 * Y - 1
    pair = K * (s[:, E[:, 0]] * s[:, E[:, 1]] - 1).sum(1) if K else np.zeros(len(Y))
    def mp(f):
        a = f * Y.sum(1) + pair; p = np.exp(a - a.max()); return float((p[:, None] * Y).sum(0).mean() / p.sum())
    f = brentq(lambda f: mp(f) - 1 / 6, -12, 5); base = jnp.asarray(f * Y.sum(1) + pair, jnp.float32); YT = jnp.asarray(Y.T)
    if extra.startswith("ov"):
        J1 = float(extra[2:]); b1 = np.arange(D) // c; b2 = (b1 + 1) % M if topo == "ring" else np.minimum(b1 + 1, M - 1)
        both = Y[:, b1] * Y[:, b2]; one = np.abs(Y[:, b1] - Y[:, b2]); one[:, b1 == b2] = 0
        both, one = jnp.asarray(both.T), jnp.asarray(one.T)
        lw = lambda h, g: (lambda q: jnp.log1p(np.tanh(J) * q) @ both + jnp.log1p(np.tanh(J1) * q) @ one)(jnp.tanh(h) * jnp.tanh(g)) + base
    else:
        lw = lambda h, g: jnp.log1p(np.tanh(J) * jnp.tanh(h) * jnp.tanh(g)).reshape(*h.shape[:-1], M, c).sum(-1) @ YT + base
    return M, YT, lw, f
def make(D, c, topo, K, rule, extra):
    if topo == "w2v":
        s = lambda h, g: (h * g).sum(-1)
        return (lambda h, g: (lambda r: (r * g, r * h))((jax.nn.sigmoid(s(h, g) - np.log(5)) - lab)[:, None])), (lambda h, g: jnp.stack([s(h, g)] * 2, -1))
    M, YT, lw, f = model(D, c, topo, K, extra)
    P = lambda h, g: jax.nn.softmax(lw(h, g), -1) @ YT.T                       # (N, M)
    if rule == "pool":
        def grad(h, g):
            r = P(h, g).mean(-1) - lab; _, vjp = jax.vjp(lambda h, g: (lambda a: a[:, -1] - a[:, 0])(lw(h, g)), h, g); return vjp(r)
    else:
        def loss(h, g):
            a = lw(h, g); A = logsumexp(a, -1)
            if rule == "own": return (A - jnp.where(lab > 0, a[:, -1], a[:, 0])).sum()
            m = jnp.where(lab[:, None, None] > 0, YT[None], 1 - YT[None]); return (A[:, None] - logsumexp(jnp.where(m > 0, a[:, None], -jnp.inf), -1)).sum()
        grad = jax.grad(loss, (0, 1))
    return grad, lambda h, g: jnp.stack([(p := P(h, g)).mean(-1), p[..., M // 2]], -1)
def run(D, c, topo, K, rule, extra, seed, lrs, keep=False):
    w, x, p0, steps = data(seed, D); grad, score = make(D, c, topo, K, rule, extra); sched = jnp.asarray((1 - np.arange(steps) / steps).clip(1e-3), jnp.float32)
    def one(lr):
        def st(p, a):
            w_, x_, s = a; dh, dg = grad(p[0][w_], p[1][x_]); return jnp.stack([p[0].at[w_].add(-lr * s * dh), p[1].at[x_].add(-lr * s * dg)]), None
        return jax.lax.scan(st, p0, (w, x, sched))[0]
    one = jax.jit(one); sc = jax.jit(score); out = []
    for lr in lrs:
        p = one(jnp.float32(lr)); f = lambda a, b: np.concatenate([np.asarray(sc(p[0][a[i:i + 20000]], p[1][b[i:i + 20000]])) for i in range(0, len(a), 20000)])
        s = f(d[:, 0], d[:, 1]); gs = np.mean([((s > t) + .5 * (s == t)).mean(0) for t in (f(d[:, 0], dn[:, k]) for k in range(dn.shape[1]))], 0) - .5
        out.append((round(float(gs[0]), 4), round(float(gs[1]), 4)))
        if keep: np.save(f"../../../.tmp/tracks/C/emb_{topo}_K{K}_{rule}{extra}_D{D}_c{c}_lr{lr}_s{seed}.npy", np.asarray(p))
    return out
if __name__ == "__main__":
    D, c = int(sys.argv[1]), int(sys.argv[2]); lrs = [float(a) for a in sys.argv[5].split(",")]; keep = len(sys.argv) > 6
    for spec in sys.argv[4].split(","):
        topo, K, rule, extra = (spec.split(":") + [""] * 3)[:4]
        for seed in map(int, sys.argv[3].split(",")):
            t = time.time(); o = run(D, c, topo, float(K or 0), rule, extra, seed, lrs, keep)
            rec = dict(D=D, c=c, topo=topo, K=float(K or 0), rule=rule, extra=extra, seed=seed, **{str(l): v for l, v in zip(lrs, o)}); open(OUT, "a").write(json.dumps(rec) + "\n")
            print(D, c, spec, "s", seed, dict(zip(lrs, o)), f"{time.time() - t:.0f}s", flush=True)
