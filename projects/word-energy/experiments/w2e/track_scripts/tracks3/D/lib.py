import json, sys, time
from pathlib import Path
import numpy as np, jax, jax.numpy as jnp
import big as G, rw, blocks as B
import pipe
HERE = Path(__file__).resolve().parent; pipe.HERE = HERE / "data"     # private copies: caches never land in the shared folder
c, KN, K, KTOP, TAU = 3, 5, 1.25, 50, .1
T = np.load(G.H.parent / "sgns_distill_v1/runs/teacher.npz")

def teacher(V):
    ok = T["gnews_ok"][:V]; g = T["gnews"][:V].astype(np.float32); g[~ok] = 0; g -= g[ok].mean(0) * ok[:, None]; return g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9), ok

def held(a, b):                                                        # 10% of unordered pairs are never trained
    lo, hi = np.minimum(a, b).astype(np.uint64), np.maximum(a, b).astype(np.uint64); return ((lo * np.uint64(2654435761) + hi * np.uint64(40503) + (lo ^ hi) * np.uint64(97)) >> np.uint64(5)) % np.uint64(10) == 0

def topk(V, rows, V0, tag):
    """KTOP nearest teacher neighbours of `rows` among the first V0 words, in blocks"""
    f = HERE / f"data/top_{tag}.npz"
    if f.exists(): z = np.load(f); return z["i"], z["s"]
    u, ok = teacher(V); C = u[:V0]; I, S = [], []
    for a in range(0, len(rows), 500):
        r = rows[a:a + 500]; s = u[r] @ C.T; s[:, ~ok[:V0]] = -9; m = r < V0; s[np.nonzero(m)[0], r[m]] = -9; i = np.argpartition(-s, KTOP, 1)[:, :KTOP]; t = np.take_along_axis(s, i, 1); o = np.argsort(-t, 1); I.append(np.take_along_axis(i, o, 1).astype(np.int32)); S.append(np.take_along_axis(t, o, 1).astype(np.float32))
    I, S = np.concatenate(I), np.concatenate(S); np.savez(f, i=I, s=S); return I, S

class Lists:
    def __init__(s, V, rows, V0, tag, tau=TAU):
        s.rows = rows; s.I, S = topk(V, rows, V0, tag); p = np.exp((S - S[:, :1]) / tau); s.h = held(np.repeat(rows[:, None], KTOP, 1), s.I); s.pall = p / p.sum(1, keepdims=True); p = p * ~s.h + 1e-12; s.p = p / p.sum(1, keepdims=True); s.cdf = np.cumsum(s.p, 1).astype(np.float32)
    def draw(s, r, j): return s.I[j, np.minimum((s.cdf[j] < r.random(len(j), np.float32)[:, None]).sum(1), KTOP - 1)]

def cdf_of(p): q = np.cumsum(p / p.sum()); q[-1] = 1; return q
pick = lambda q, r, shape: np.searchsorted(q, r.random(shape), "right").clip(0, len(q) - 1)

class Joint:
    """centre w ~ count^alpha (alpha 0 = uniform), v ~ teacher list, negatives ~ (context marginal)^.75"""
    def __init__(s, V, alpha=0.):
        _, ok = teacher(V); s.V = V; s.ok = ok; rows = np.nonzero(ok)[0]; s.L = Lists(V, rows, V, f"V{V}"); n = np.load(HERE / "data/vocab.npz")["count"][:V][rows].astype(float) ** alpha; s.pw = n / n.sum(); s.cw = cdf_of(s.pw)
        m = np.bincount(s.L.I.ravel(), (s.L.p * s.pw[:, None]).ravel(), V); s.noise = np.where(ok, (m + .1 / V) ** .75, 0); s.cn = cdf_of(s.noise)
    def batch(s, r, n):
        j = pick(s.cw, r, n); w = s.L.rows[j]; return np.repeat(w[:, None], KN + 1, 1), np.concatenate([s.L.draw(r, j)[:, None], pick(s.cn, r, (n, KN))], 1)

class Rare:
    """new words V0..V only, against core words; half of the positives train h of the new word, half train g. Every new word appears equally often."""
    def __init__(s, V, V0, core):
        _, ok = teacher(V); s.rows = np.nonzero(ok)[0]; s.rows = s.rows[s.rows >= V0]; s.L = Lists(V, s.rows, V0, f"V{V}c{V0}"); s.cn = core.cn; s.V0 = V0; s.perm = np.zeros(0, int)
    def batch(s, r, n):
        while len(s.perm) < n: s.perm = np.concatenate([s.perm, r.permutation(2 * len(s.rows))])       # no word twice in a batch as long as n < 2 x new words
        t, s.perm = s.perm[:n], s.perm[n:]; j, g = t // 2, t % 2 == 1; w = np.repeat(s.rows[j][:, None], KN + 1, 1); x = np.concatenate([s.L.draw(r, j)[:, None], pick(s.cn, r, (n, KN))], 1); g = g[:, None]; return np.where(g, x, w), np.where(g, w, x)

def fit(P, p, n, lr, arm="own", batch=1024, seed=0, frozen=0, lsb=-14., S0=512, NB=8, D=48, decay=True, avg=False):
    """n positives. lr for w2v/own (summed gradient, linear decay). surr: integer rule with LSB 2^lsb, S falling as in big.py."""
    CH = max(40960 // batch, 1); Q = max(round(n / (batch * CH)), 1); r = np.random.default_rng([seed, 11]); lab = jnp.tile(jnp.arange(KN + 1) == 0, batch).astype(jnp.float32); G.NB = NB; rw.field_f(D // c, K); grad = B.w2v_grad(B.OFFSET) if arm == "w2v" else rw.own_grad(K, c); L = 2. ** lsb
    def make(S):
        def f(p, a):
            w, x, l, k = a; h, g = p[0][w], p[1][x]
            d = G.surr(k, h, g, lab, K, S)[0].astype(jnp.float32) * L if arm == "surr" else -l * jnp.concatenate(grad(None, h, g, lab), 1)
            return (p[0].at[w].add(d[:, :D] * (w >= frozen)[:, None]), p[1].at[x].add(d[:, D:] * (x >= frozen)[:, None])), None
        return jax.jit(lambda p, a: jax.lax.scan(f, p, a)[0])
    Ss = np.clip(2 ** np.round(np.log2(np.maximum(S0 * (1 - np.arange(Q) / Q), 1))), max(S0 // 16, 1), S0).astype(int) if arm == "surr" else np.zeros(Q, int); fs = {}; keys = jax.random.split(jax.random.key(seed + 5, impl="rbg"), Q * CH); t = time.time(); p = tuple(map(jnp.asarray, p))
    for q in range(Q):
        z = [P.batch(r, batch) for _ in range(CH)]; w, x = [np.stack([y[i].ravel() for y in z]).astype(np.int32) for i in (0, 1)]; S = int(Ss[q])
        p = jax.block_until_ready(fs.setdefault(S, make(S))(p, (w, x, jnp.asarray(lr * np.clip(1 - (q * CH + np.arange(CH)) / (Q * CH), 1e-3, 1), jnp.float32), keys[q * CH:(q + 1) * CH])))
    return tuple(map(np.asarray, p)), dict(pos=Q * CH * batch, sec=round(time.time() - t))

init = lambda V, seed=0, D=48: tuple(np.random.default_rng([seed, 1]).normal(0, .1, (2, V, D)).astype(np.float32))

_ev = {}
def evalset(V):
    if V in _ev: return _ev[V]
    u, ok = teacher(V); rows = np.nonzero(ok)[0]; r = np.random.default_rng([99, V]); L = Lists(V, rows, V, f"V{V}"); q = np.sort(r.choice(len(rows), min(1500, len(rows)), False)); j = r.integers(0, len(rows), 60000); pr = L.pall * L.h; has = pr.sum(1) > 0; j = j[has[j]]; cd = np.cumsum(pr[j] / pr[j].sum(1, keepdims=True), 1); v = L.I[j, np.minimum((cd < r.random(len(j))[:, None]).sum(1), KTOP - 1)]
    neg = rows[r.integers(0, len(rows), (len(j), 10))]; w = rows[j]; bad = (neg[:, :, None] == L.I[j][:, None, :]).any(2) | (neg == w[:, None])
    a = np.concatenate([np.repeat(rows[q], 20), rows[r.integers(0, len(rows), 30000)]]); b = np.concatenate([L.I[q][:, r.permutation(KTOP)[:20]].ravel(), rows[r.integers(0, len(rows), 30000)]])
    d, n, _ = pipe.dev_set(V); m = ok[d].all(1); d, n = d[m], n[m]; _ev[V] = (u, ok, rows, L, q, w, v, neg, bad, a, b, (u[a] * u[b]).sum(1), d, n, ok[n]); return _ev[V]

def scorer(p, arm):
    h, g = p
    if arm == "cos": return lambda a, b: (h[a] * g[b]).sum(1)
    D = h.shape[1]; f = jax.jit(lambda a, b: (a * b).sum(1) if arm == "w2v" else rw.marginals(rw.log_R(a, b, c) + rw.field_f(D // c, K), K).mean(1)); rw.field_f(D // c, K); return lambda a, b: np.asarray(f(h[a], g[b]))

def evaluate(p, arm, V, bins=(0, 1000, 2000, 5000, 20000, 30000)):
    """hold: AUC-.5 of teacher edges never trained vs uniform non-neighbours; r10: overlap of the 10 nearest words by cosine (h and g joined) with the teacher's 10; rho: Spearman with teacher cosine; dev: corpus DEV gain"""
    from scipy.stats import rankdata
    u, ok, rows, L, q, w, v, neg, bad, a, b, tc, d, n, nok = evalset(V); f = scorer(p, arm)
    def auc(w, v, neg, use):
        s = f(w, v); t = np.zeros(len(w)); m = np.zeros(len(w))
        for k in range(neg.shape[1]): x = f(w, neg[:, k]); t += use[:, k] * ((s > x) + .5 * (s == x)); m += use[:, k]
        return t[m > 0] / m[m > 0] - .5
    ho = auc(w, v, neg, ~bad); dv = auc(d[:, 0], d[:, 1], n, nok); unit = lambda x: x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9); e = unit(p[0]) if arm == "cos" else np.concatenate([unit(p[0]), unit(p[1])], 1) / 2 ** .5; e = e.astype(np.float32); e[~ok] = 0; hit = []
    for i in range(0, len(q), 250):
        z = rows[q[i:i + 250]]; s = e[z] @ e.T; s[:, ~ok] = -9; s[np.arange(len(z)), z] = -9; o = np.argpartition(-s, 10, 1)[:, :10]; hit.append((o[:, :, None] == L.I[q[i:i + 250]][:, None, :10]).any(2).mean(1))
    hit = np.concatenate(hit); sc = (e[a] * e[b]).sum(1); rho = np.corrcoef(rankdata(sc), rankdata(tc))[0, 1]; o = dict(hold=ho.mean(), r10=hit.mean(), rho=rho, dev=dv.mean())
    for lo, hi in zip(bins, bins[1:]):
        if lo < V: m = (rows[q] >= lo) & (rows[q] < hi); k = (w >= lo) & (w < hi); o[f"r10_{lo}"] = hit[m].mean(); o[f"hold_{lo}"] = ho[k].mean()
    return {k: round(float(x), 4) for k, x in o.items()}

def log(**k):
    s = json.dumps(k); print(s, flush=True); open(HERE / "log.jsonl", "a").write(s + "\n")
