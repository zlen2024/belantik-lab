"""Track A: teacher pairs at V=5000, D=48. python t.py NEG ARM K step seeds positives [J] [teacher]
NEG: noise | hard (2 of 5 negatives from teacher rank 11-100) | soft (same candidates as hard, label = random bit with teacher probability) | softn (noise candidates, soft labels)
Held-out word pairs (10% tune, 10% report, by symmetric hash) never enter training."""
import sys, json, time, os
from pathlib import Path
A = Path(__file__).resolve().parent
sys.path.insert(0, str(Path.cwd()))
import big, numpy as np, jax, jax.numpy as jnp
from big import V, KN, BATCH, CH, c, rw, eng, B
T = A.parents[2] / "experiments/w2e/sgns_distill_v1/runs/teacher.npz"
unit = lambda x: x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)

def teacher(name="gnews"):
    z = np.load(T); ok = np.ones(V, bool); parts = []
    for n in name.split("+"): ok &= z[n + "_ok"][:V]; parts.append(z[n][:V].astype(np.float32))
    parts = [unit(p - p[ok].mean(0)) for p in parts]; X = unit(np.concatenate(parts, 1)); X[~ok] = 0
    return X, ok, z["words"][:V]

def split():
    r = np.random.default_rng(99).random((V, V), np.float32); r = np.triu(r, 1); r = r + r.T; np.fill_diagonal(r, .5)
    return np.where(r < .1, 1, np.where(r < .2, 2, 0)).astype(np.int8)       # 1 tune, 2 report

class TPairs:
    def __init__(s, X, ok, hold, cnt, mode, temp=.06):
        s.mode = mode; s.X = X; s.ok = ok; C = (X @ X.T).astype(np.float32); C[:, ~ok] = -9; np.fill_diagonal(C, -9); C[hold > 0] = -9
        o = np.argpartition(-C, 100, 1)[:, :100]; o = np.take_along_axis(o, np.argsort(-np.take_along_axis(C, o, 1), 1), 1); s.nb = o.astype(np.int32)
        s.th = C[np.arange(V), o[:, 9]]; s.bad = (C < -5); s.C = C
        s.k = int(mode[-1]) if mode[-1].isdigit() else 2 if mode in ("hard", "soft") else 0
        if "wide" in mode: tau = float(os.environ.get("TAU", .1)); s.F = np.cumsum(np.exp((C - C.max(1, keepdims=True)) / tau, dtype=np.float32), 1, dtype=np.float32); s.F /= s.F[:, -1:]     # positives from softmax(cos/tau) over all allowed words
        w = 1 / np.log2(np.arange(10) + 2); s.cp = np.cumsum(w / w.sum()); s.cp[-1] = 1
        q = cnt ** .75 * ok; s.q = .5 * q / q.sum() + .5 * ok / ok.sum(); s.cq = np.cumsum(s.q); s.cq[-1] = 1; s.temp = temp; s.delta = 0.
        if "soft" in mode:                                                 # shift so that the mean label is 1/6, the base rate the hub field is set for
            r = np.random.default_rng(5); wd, x = s.cand(r, 60_000); m = (C[wd, x] - s.th[wd]) / temp; lo, hi = -20., 20.
            for _ in range(50): d = (lo + hi) / 2; lo, hi = (lo, d) if (1 / (1 + np.exp(-(m + d)))).mean() > 1 / 6 else (d, hi)
            s.delta = d
    def noise(s, r, sh): return np.searchsorted(s.cq, r.random(sh), "right").clip(0, V - 1)
    def cand(s, r, n):
        w = s.noise(r, n); x = np.empty((n, KN + 1), np.int64); x[:, 0] = s.nb[w, np.searchsorted(s.cp, r.random(n), "right").clip(0, 9)]
        k = s.k
        if "wide" in s.mode:
            o = np.argsort(w, kind="stable"); b = np.flatnonzero(np.r_[True, np.diff(w[o]) > 0, True]); u = r.random(n).astype(np.float32)
            for i, j in zip(b[:-1], b[1:]): x[o[i:j], 0] = np.searchsorted(s.F[w[o[i]]], u[o[i:j]] * .999999, "right")
            x[:, 0] = x[:, 0].clip(0, V - 1)
        if k: x[:, 1:1 + k] = s.nb[w[:, None], r.integers(10, 100, (n, k))]
        W = np.repeat(w[:, None], KN + 1, 1); y = s.noise(r, (n, KN - k))
        for _ in range(8):
            b = s.bad[W[:, 1 + k:], y]
            if not b.any(): break
            y[b] = s.noise(r, int(b.sum()))
        x[:, 1 + k:] = y; return W, x
    def chunk(s, seed, q):
        r = np.random.default_rng([seed, 7, q]); w, x = s.cand(r, BATCH * CH); assert s.ok[x].all(); l = np.zeros(x.shape, np.float32); l[:, 0] = 1
        if "soft" in s.mode: p = 1 / (1 + np.exp(-((s.C[w, x] - s.th[w]) / s.temp + s.delta))); l = np.floor(8 * p + r.random(p.shape)).astype(np.float32) / 8 if 'q8' in s.mode else (r.random(p.shape) < p).astype(np.float32)     # q8: integer target count 0..8, randomly rounded, for the 8 hub reads
        return [a.reshape(CH, -1) for a in (w.astype(np.int32), x.astype(np.int32), l)]

def train(P, arm, seeds, K, step, D=48, positives=1_638_400, J=1., init=None):
    """copy of big.train with one label per example; arms own, w2v, surr"""
    n = len(seeds); Q = positives // (BATCH * CH); ints = arm == "surr"; lsb = 2. ** step if ints else None; rw.J = J; rw.field_f(D // c, K)
    p0 = np.concatenate([np.random.default_rng([s, 1]).normal(0, .1, (2, V, D)) for s in seeds], 1) if init is None else init
    p0 = np.round(p0 / lsb).astype(np.int32) if ints else p0.astype(np.float32); grad = None if ints else B.w2v_grad(B.OFFSET) if arm == "w2v" else rw.own_grad(K, c)
    def make(S):
        def f(p, a):
            w, x, l, k, y = a
            if ints: d = big.surr(k, p[0][w] * lsb, p[1][x] * lsb, y, K, S)[0]
            else: d = -l * jnp.concatenate(grad(None, p[0][w], p[1][x], y), 1)
            return (p[0].at[w].add(d[:, :D]), p[1].at[x].add(d[:, D:])), None
        return jax.jit(lambda p, a: jax.lax.scan(f, p, a)[0])
    fs = {}; p = (jnp.asarray(p0[0]), jnp.asarray(p0[1])); keys = jax.random.split(jax.random.key(4000 + seeds[0]), Q * CH); Ss = big.S_of(Q)
    with eng.patched(True, True):
        for q in range(Q):
            z = [P.chunk(s, q) for s in seeds]; w, x = [np.concatenate([y[i] + j * V for j, y in enumerate(z)], 1).astype(np.int32) for i in (0, 1)]; y = np.concatenate([a[2] for a in z], 1); S = int(Ss[q]) if ints else 0
            lr = 0 if ints else step * np.clip(1 - (q * CH + np.arange(CH)) / (Q * CH), 1e-3, 1)
            p = jax.block_until_ready(fs.setdefault(S, make(S))(p, (w, x, jnp.asarray(np.broadcast_to(lr, (CH,)), jnp.float32), keys[q * CH:(q + 1) * CH], y)))
    rw.J = 1.; e = np.stack([np.asarray(y).reshape(n, V, D) for y in p], 1); return (e * lsb if ints else e).astype(np.float32)

def score_rows(e, rows, arm, K):
    """symmetrised model score, rows x V: dot product or exact mean P(y=+1)"""
    if arm == "cos": u = unit(e); return u[rows] @ u.T
    if arm == "w2v": return e[0][rows] @ e[1].T + e[1][rows] @ e[0].T
    f = jax.jit(lambda a, b: rw.marginals(rw.log_R(a[None], b, c) + rw.field_f(e.shape[2] // c, K), K).mean(1)); rw.field_f(e.shape[2] // c, K)
    return np.stack([np.asarray(f(e[0][i], e[1])) + np.asarray(f(e[1][i], e[0])) for i in rows])

ROWS = np.random.default_rng(3).choice(V, 400, replace=False)
def fidelity(S, X, ok, hold, part):
    """held-out pairs only. near: AUC-.5 of teacher rank<=10 v random; hard: rank<=10 v rank 11-100; rho: Spearman with teacher cosine; r10: top-10 overlap among held-out candidates"""
    C = X[ROWS] @ X.T; out = []
    rk = lambda v: np.argsort(np.argsort(v))
    for j, i in enumerate(ROWS):
        if not ok[i]: continue
        full = C[j].copy(); full[~ok] = -9; full[i] = -9; rank = rk(-full); m = (hold[i] == part) & ok; m[i] = False
        s, t, r = S[j][m], C[j][m], rank[m]; top, mid, far = s[r < 10], s[(r >= 10) & (r < 100)], s[r >= 100]
        a = lambda u, v: ((u[:, None] > v).mean() + .5 * (u[:, None] == v).mean() - .5) if len(u) and len(v) else np.nan
        out.append([a(top, far), a(top, mid), np.corrcoef(rk(s), rk(t))[0, 1], len(set(np.argsort(-s)[:10]) & set(np.argsort(-t)[:10])) / 10])
    return np.nanmean(np.array(out), 0)

def reads(e, arm, K, X, ok, hold, part):
    r = dict(score=fidelity(score_rows(e, ROWS, arm, K), X, ok, hold, part))
    g = np.concatenate([e[0] - e[0][ok].mean(0), e[1] - e[1][ok].mean(0)], 1) if arm != "cos" else e; g = e[0] - e[0][ok].mean(0) + e[1] - e[1][ok].mean(0) if arm != "cos" else e
    r["cosA"] = fidelity(score_rows(g, ROWS, "cos", K), X, ok, hold, part); return {k: [round(float(x), 4) for x in v] for k, v in r.items()}

def corpus_gain(e, arm, K, d, neg): return float(big.auc(e, dict(arm=arm, K=K, D=e.shape[2], step=0), d, neg).mean())

if __name__ == "__main__":
    """python t.py POSITIVES config ...   config = mode:arm:step:seeds[:tau[:temp[:J[:K]]]]; stops starting new ones after LIMIT seconds"""
    import pipe; t0 = time.time(); X, ok, words = teacher(os.environ.get("TEACH", "gnews")); hold = split(); cnt = pipe.Pairs(V, part="dev").count; d, neg, _ = pipe.dev_set(V); d, neg = d[:20000], neg[:20000]; last = None; pos = int(float(sys.argv[1]))
    for cf in sys.argv[2:]:
        if time.time() - t0 > float(os.environ.get("LIMIT", 200)): print("SKIPPED", cf, flush=True); continue
        z = cf.split(":") + [""] * 8; mode, arm, step, seeds = z[0], z[1], float(z[2]), [int(x) for x in z[3].split(",")]; tau, temp, J, K = z[4] or ".1", float(z[5] or .06), float(z[6] or 1), float(z[7] or 1.25); os.environ["TAU"] = tau
        if last != (mode, tau, temp): P = None; P = TPairs(X, ok, hold, cnt, mode, temp); last = (mode, tau, temp)
        t1 = time.time(); e = train(P, arm, seeds, K, step, positives=pos, J=J); t2 = time.time() - t1; ev = "w2v" if arm == "w2v" else "own"
        for s in range(len(seeds)):
            rw.J = J; dv = corpus_gain(e[s], ev, K, d, neg); r = {p: reads(e[s], ev, K, X, ok, hold, n) for p, n in (("tune", 1), ("rep", 2))}; rw.J = 1.
            print(cf, "seed", seeds[s], "corpus", round(dv, 4), "tune", r["tune"]["score"], r["tune"]["cosA"], "| rep", r["rep"]["score"], r["rep"]["cosA"], "max", round(float(abs(e[s]).max()), 2), "delta", round(float(P.delta), 2), round(t2), "s", flush=True)
            with open(A / "results.jsonl", "a") as f: f.write(json.dumps(dict(cf=cf, pos=pos, teacher=os.environ.get("TEACH", "gnews"), seed=seeds[s], corpus=dv, train_s=t2, **r)) + "\n")
