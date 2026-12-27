"""SURROGATE training (exact moments + modelled count noise, big.py arm surr) on teacher pairs.
python tr.py SEED POS JOB...   JOB = mode:K:J:S0:init   mode hard|soft|ov|tilt|w2v|pca|warm(no training)   init r (random) or w<alpha>"""
import json, sys, time; from tea import *
import big as G, blocks as B, rw, jax, jax.numpy as jnp
from pipe import dev_set, Pairs
PP = Pairs(V)
from scipy.stats import spearmanr
import os; ETAU = .05
seed, POS = int(sys.argv[1]), int(float(sys.argv[2])); TAU, TOP, KN, BA, CH, D, M, c, LSB = float(os.environ.get("TAU", .05)), int(os.environ.get("TOP", 200)), 5, 1024, 40, 48, 16, 3, 2. ** -14
T, ok = load(); Pn = noise() * ok; Pn /= Pn.sum(); cn = np.cumsum(Pn); cn[-1] = 1; cos = (T @ T.T).astype(np.float32); pc = pca(T, ok)
s = cos.copy(); s[:, ~ok] = -9; np.fill_diagonal(s, -9); I = np.arange(V)
for a in range(0, V, 500): s[a:a + 500][held(I[a:a + 500, None], I[None])] = -9
top = np.argpartition(-s, TOP, 1)[:, :TOP]; q = np.exp(np.take_along_axis(s, top, 1).astype(np.float64) / TAU); lZ = np.log(q.sum(1)); q /= q.sum(1, keepdims=True); eff = float(np.exp(np.median(-(q * np.log(q)).sum(1)[ok]))); cdf = np.cumsum(q, 1); cdf[:, -1] = 1; cdf = (cdf + I[:, None]).ravel(); del s
lPn = np.log(np.maximum(Pn, 1e-12))
def chunk(qi, src='t'):
    r = np.random.default_rng([seed, 7, qi]); n = CH * BA; w = np.searchsorted(cn, r.random(n)).clip(0, V - 1); j = np.searchsorted(cdf, w + r.random(n)).clip(w * TOP, w * TOP + TOP - 1); v = top[w, j - w * TOP]; ng = np.searchsorted(cn, r.random((n, KN))).clip(0, V - 1)
    if src != 't': cp = PP.draw(r, n); u = np.arange(n) % 2 == 0 if src == 'x' else np.ones(n, bool); w = np.where(u, cp[:, 0], w); v = np.where(u, cp[:, 1], v); ng = np.where(u[:, None], PP.negatives(r, (n, KN)), ng)
    x = np.concatenate([v[:, None], ng], 1); w = np.repeat(w[:, None], KN + 1, 1)
    z = cos[w, x] / TAU - lZ[w] - np.log(KN) - lPn[x]; m = ~held(w, x) & (w != x); return [a.reshape(CH, -1) for a in (w.astype(np.int32), x.astype(np.int32), z.astype(np.float32), cos[w, x], m)]
# ---- evaluation sets (never trained on): held-out teacher pairs and corpus DEV
r = np.random.default_rng(77); n = 30000; w = np.searchsorted(cn, r.random(n * 12)).clip(0, V - 1); s = np.repeat(np.arange(n * 12), 1); C_ = r.integers(0, V, (n * 2, 2)); h = held(C_[:, 0], C_[:, 1]) & ok[C_].all(1) & (C_[:, 0] != C_[:, 1]); RP = C_[h][:6000]
ev = []; 
for a in w[:20000]:
    k = np.flatnonzero(held(np.int64(a), I) & ok & (I != a)); p = np.exp((cos[a, k] - cos[a, k].max()) / ETAU).astype(np.float64); ev.append((a, k[np.searchsorted(np.cumsum(p) / p.sum(), r.random()).clip(0, len(k) - 1)]))
    if len(ev) == 8000: break
ev = np.array(ev); en = np.searchsorted(cn, r.random((8000, 10))).clip(0, V - 1); d, dn, _ = dev_set(V, 60_000)
Q = r.choice(np.flatnonzero(ok), 400, False); t10 = np.argsort(-np.where(ok & (I != Q[:, None]), cos[Q], -9), 1)[:, :10]
def scores(e, K, J, dot):
    rw.J = J; f = jax.jit(lambda a, b: (a * b).sum(1) if dot else rw.marginals(rw.log_R(a, b, c) + rw.field_f(M, K), K).mean(1)); e = jnp.asarray(e, jnp.float32); sc = lambda i, j: np.concatenate([np.asarray(f(e[0][i[a:a + 60000]], e[1][j[a:a + 60000]])) for a in range(0, len(i), 60000)])
    def au(p, neg): x = sc(p[:, 0], p[:, 1]); return float(np.mean([((x > t) + .5 * (x == t)).mean() for t in (sc(p[:, 0], neg[:, k]) for k in range(neg.shape[1]))]) - .5)
    u = np.asarray(e[0] + e[1]); u = u / np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-9); g = u[Q] @ u.T; g[:, ~ok] = -9; g[np.arange(400), Q] = -9; b = np.argsort(-g, 1)[:, :10]
    o = dict(held_gain=au(ev, en), dev_gain=au(d, dn), rho=float(spearmanr(sc(RP[:, 0], RP[:, 1]), cos[RP[:, 0], RP[:, 1]])[0]) if J or dot else 0., cos_rho=float(spearmanr((u[RP[:, 0]] * u[RP[:, 1]]).sum(1), cos[RP[:, 0], RP[:, 1]])[0]), cos_r10=float(np.mean([len(set(x) & set(y)) / 10 for x, y in zip(b, t10)]))); rw.J = 1.; return {k: round(v, 4) for k, v in o.items()}
def inc(key, h, g, L, sh, K, S):
    k = jax.random.split(key, 2); P = rw.marginals(rw.log_R(h, g, c) + rw.field_f(M, K) + sh, K); n = (jax.random.uniform(k[0], (8,) + P.shape) < P).sum(0).astype(jnp.float32); a, b, t = jnp.tanh(h), jnp.tanh(g), np.tanh(rw.J); z = 1 + t * a * b
    on = jnp.concatenate([(a + t * b) / z, (b + t * a) / z], 1); off = jnp.concatenate([a, b], 1); dl = jnp.round((on - off) * S + jnp.sqrt((G.TAU_ON * (1 - on ** 2) + 1 - off ** 2) * S / 2) * jax.random.normal(k[1], on.shape)); rr = jnp.repeat(n - L, c, 1); return -(jnp.concatenate([rr, rr], 1) * dl).astype(jnp.int32)
def train(mode, K, J, S0, init):
    NQ = POS // (BA * CH); r = np.random.default_rng([seed, 1]); e0 = r.normal(0, .1, (2, V, D)) if init == "r" else np.stack([pc, pc]) * float(init[1:]) * D ** .5; lab = jnp.tile(jnp.arange(KN + 1) == 0, BA).astype(jnp.float32); th = float(np.quantile(chunk(9999)[3], .85))
    src = 't'
    if mode[:2] in ('c-', 'x-'): src, mode = mode[0], mode[2:]
    if mode in ("pca", "warm"): return e0, 0.
    t0 = time.time(); w2 = mode == "w2v"; rw.J = J; rw.field_f(M, K); p = tuple(jnp.asarray(e0 if w2 else np.round(e0 / LSB), jnp.float32 if w2 else jnp.int32)); fs = {}; Ss = np.clip(2 ** np.round(np.log2(np.maximum(S0 * (1 - np.arange(NQ) / NQ), 1))), max(S0 // 16, 4), S0).astype(int); f0 = rw.field_f(M, K)
    def make(S):
        def f(p, a):
            w, x, z, cs, m, k, lr = a; h, g = p[0][w], p[1][x]
            if w2: dd = -lr * m[:, None] * jnp.concatenate(B.w2v_grad(B.OFFSET)(None, h, g, lab), 1)
            else:
                k1, k2 = jax.random.split(k); sh = 0.
                L = 8 * lab if mode == "hard" else jnp.floor(8 * jax.nn.sigmoid(z) + jax.random.uniform(k1, z.shape)) if mode == "softd" else (jax.random.uniform(k1, (8,) + z.shape) < jax.nn.sigmoid((cs - th) / .07)).sum(0) if mode == "ov" else jnp.full(z.shape, 4.)
                if mode == "tilt": sh = -f0 - jnp.clip(z, -6, 6)[:, None] / M
                dd = inc(k2, h * LSB, g * LSB, L[:, None], sh, K, S) * m[:, None]
            return (p[0].at[w].add(dd[:, :D]), p[1].at[x].add(dd[:, D:])), None
        return jax.jit(lambda p, a: jax.lax.scan(f, p, a)[0])
    ks = jax.random.split(jax.random.key(4000 + seed, impl="rbg"), NQ * CH)
    for q in range(NQ): S = 0 if w2 else int(Ss[q]); lr = S0 / 1000 * np.clip(1 - (q * CH + np.arange(CH)) / (NQ * CH), 1e-3, 1); p = jax.block_until_ready(fs.setdefault(S, make(S))(p, (*chunk(q, src), ks[q * CH:(q + 1) * CH], jnp.asarray(lr, jnp.float32))))
    rw.J = 1.; return np.stack([np.asarray(y) for y in p]) * (1 if w2 else LSB), time.time() - t0
print("eff neighbours", round(eff, 1), "dev", len(d), flush=True)
for job in sys.argv[3:]:
    mode, K, J, S0, init = job.split(":"); K, J, S0 = float(K), float(J), int(S0); e, t = train(mode, K, J, S0, init); o = dict(tau=TAU, job=job, seed=seed, pos=POS, sec=round(t), max=round(float(abs(e).max()), 2), rms=round(float((e ** 2).mean() ** .5), 3), **scores(e, K, J, mode[-3:] in ("w2v", "pca"))); print(json.dumps(o), flush=True); open(C / "runs/tr.jsonl", "a").write(json.dumps(o) + "\n")
