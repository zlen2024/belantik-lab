"""Two field rows per word. Shared code for DEV and TEST: label-free host clusters, teacher targets, exact training, scoring. True identities (key files) are read for scoring only,
except that the merged word's single teacher vector is the mean of the two originals, as a real ambiguous word has one vector."""
import json, sys, time; from pathlib import Path; H = Path(__file__).resolve().parent; W = H.parent; RUN = H / "runs"; sys.path[:0] = [str(H), str(W / "sgns_distill_v1")]
import distill as d, refs, numpy as np, jax, jax.numpy as jnp; from distill import rw, big; import load
V, C, D, B_, STEPS = 5000, 3, 48, 8, 240; LSB = 2. ** -13; t0 = time.time()
n = lambda x: x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9); lse = lambda a: np.logaddexp(a[0], a[1])
TW = W / "sgns_distill_v1/runs"; tabint = lambda a, K, sd: np.load(TW / f"final_{a}_K{float(K)}_J1.0_gnews+v3_s{sd}.npy")
def table(a, K, sd): e = tabint(a, K, sd).astype(np.float32); return e * (LSB if abs(e).max() > 50 else 1)
X, ok = d.rows("gnews+v3", V); X = (d.unit(X - X[ok].mean(0)) * ok[:, None]).astype(np.float32); _z = np.load(W / "sgns_vocab5k_v1/runs/data/vocab.npz"); words, cnt = _z["words"][:V], _z["count"][:V]; IDF = np.log(cnt.sum() / cnt).astype(np.float32)
E0 = table("reads", 1.25, 0); std = (E0 - E0.mean(0)).std()
def pcaT(k): q = refs.pca(X.astype(np.float64), k, .5).astype(np.float32); return q * std / q.std()
pca, p200 = pcaT(48), pcaT(200); MC = np.load(RUN / "mean_ctx.npz")["pca48"]; usable = np.r_[ok, np.zeros(65536 - V, bool)]; clean = lambda c: np.where((c >= 100) & (c < V) & usable[c], c, V).astype(int)
def pool(T, ctx):                                                               # idf weighted mean of context rows, computed by the host
    T1 = np.r_[T, np.zeros((1, T.shape[1]), T.dtype)]; q = np.r_[IDF, 0.].astype(np.float32); out = np.zeros((len(ctx), T.shape[1]), np.float32); m = np.zeros(len(ctx), np.float32)
    for k in range(ctx.shape[1]): c = ctx[:, k]; out += q[c][:, None] * T1[c]; m += q[c]
    return out / np.maximum(m, 1e-9)[:, None]
class Panel:
    def __init__(s, part):
        P = load.dev(part); s.part = part; w2 = {w: i for i, w in enumerate(words)}; s.NP = len(P["pairs"]); pr = [None] * s.NP
        for x in P["pairs"]: pr[x["pair"]] = [w2[w] for w in x["words"]]
        s.pr = np.array(pr); s.ban = s.pr.ravel(); s.pid = P["ev"]["pair"].astype(int); s.cand = P["key"]["cand"].astype(int); s.CW = clean(P["ev"]["ctx"].astype(int)); f = np.load(RUN / f"far_{part}.npz"); s.FW, s.fok = clean(f["ctx"].astype(int)), f["ok"].astype(float)
        o = np.argsort(P["tr"]["pair"], kind="stable"); s.ctx = clean(P["tr"]["ctx"].astype(int))[o]; s.pair = P["tr"]["pair"][o].astype(int); s.n_ev = np.bincount(s.pid, minlength=s.NP); s.has = s.n_ev > 0; s.P5 = [np.random.default_rng(100 + i).permutation(len(s.pid)) for i in range(5)]
        s.fit = np.flatnonzero(ok & (np.arange(V) >= 100) & ~np.isin(np.arange(V), s.ban)); s.fold = np.random.default_rng(77).permutation(s.NP) % 2; s.base = n((X[s.pr[:, 0]] + X[s.pr[:, 1]]) / 2); s.G200 = pool(p200, s.ctx); s.m200 = s.G200.mean(0)
    def clusters(s, sd):                                                         # cosine k-means, k = 2, 4 restarts, no identities
        f = RUN / f"clusters_{s.part}_s{sd}.npy"
        if f.exists(): return np.load(f)
        Z = n(s.G200 - s.m200); L = np.zeros(len(Z), np.uint8)
        for i in range(s.NP):
            m = s.pair == i; z = Z[m]; r = np.random.default_rng([sd, i]); c = z[r.integers(0, len(z), (4, 2))]
            for _ in range(15): l = np.einsum("nd,rkd->rnk", z, c).argmax(-1); c = np.stack([n(np.stack([(l == k).astype(np.float32) @ z]).squeeze(0)) for k in (0, 1)], 1)
            b = np.einsum("nd,rkd->rnk", z, c).max(-1).sum(-1).argmax(); L[m] = np.einsum("nd,kd->nk", z, c[b]).argmax(-1)
        np.save(f, L); return L
    def cm(s, Z, lab): return np.stack([[Z[(s.pair == i) & (lab == k)].mean(0) if ((s.pair == i) & (lab == k)).any() else Z[s.pair == i].mean(0) for k in (0, 1)] for i in range(s.NP)])
    def alc(s, T):                                                               # ridge map mean context -> table row, fitted on words outside the panel
        fit = s.fit; wt = np.log(cnt[fit]); A = np.c_[MC[fit], np.full(len(fit), .1)].astype(np.float64); Y = T[fit].astype(np.float64); f = np.arange(len(fit)) % 5; tr = np.trace(A.T @ A) / A.shape[1] * np.eye(A.shape[1]); sol = lambda m, l: np.linalg.solve((A[m].T * wt[m]) @ A[m] + l * tr, (A[m].T * wt[m]) @ Y[m])
        l = max((np.mean([np.mean((n(A[f == k] @ sol(f != k, l)) * n(Y[f == k])).sum(1)) for k in range(5)]), l) for l in 10. ** np.arange(-5, 1))[1]; M = sol(np.ones(len(fit), bool), l).astype(np.float32); return lambda G: np.c_[G, np.full(len(G), .1, np.float32)] @ M
    def protos(s, T, lab, base): Gp = pool(pca, s.ctx); P2 = s.alc(T)(s.cm(Gp, lab).reshape(-1, 48)).reshape(s.NP, 2, -1); Q = P2 - P2.mean(1, keepdims=True); return n(base[:, None] + Q / np.linalg.norm(Q, axis=-1, keepdims=True).mean())
    def pm(s, x, m=None): x = np.asarray(x, float); return np.bincount(s.pid, x if m is None else x * m, s.NP) / np.maximum(s.n_ev if m is None else np.bincount(s.pid, m, s.NP), 1)
    def per(s, sc): g, b, c = sc[:, :10, None], sc[:, None, 10:20], sc[:, None, 20:30]; return np.stack([s.pm(((g > y) + .5 * (g == y)).mean((1, 2))) for y in (b, c)], 1)
    def cross(s, grid):                                                          # setting chosen by M on the other half of the pairs
        A = np.stack(list(grid.values())); o = np.zeros((s.NP, 2))
        for f in (0, 1): o[s.fold == f] = A[A[:, (s.fold != f) & s.has].mean((1, 2)).argmax()][s.fold == f]
        return o
_r = np.random.default_rng(3); _a, _b = _r.choice(np.flatnonzero(ok), (2, 200000)); SD = float((X[_a] * X[_b])[_a != _b].sum(1).std())
def job(P, PT, sd):
    """word pairs and targets for rows with unit teacher vectors PT: half teacher neighbours, half random; panel words never appear. Same draws for every arm of a seed."""
    r = np.random.default_rng([sd, 5]); R = len(PT); Y = PT @ X.T / SD; Y[:, ~ok] = -99; Y[:, P.ban] = -99; nb = np.argsort(-Y, 1)[:, :300]; y0 = np.take_along_axis(Y, nb, 1); q = np.exp((y0 - y0[:, :1]) / 2); q /= q.sum(1, keepdims=True); cd = np.cumsum(q, 1); h = r.normal(0, .1, (R, 48)); al = np.setdiff1d(np.flatnonzero(ok), P.ban)
    v1 = np.stack([(r.random((R, 1)) > cd).sum(1).clip(0, 299) for _ in range(STEPS * B_ // 2)], 1); v1 = np.take_along_axis(nb, v1, 1); v2 = r.choice(al, v1.shape); v = np.concatenate([v1.reshape(R, STEPS, -1), v2.reshape(R, STEPS, -1)], 2); p = 1 / (1 + np.exp(-(np.take_along_axis(Y, v.reshape(R, -1), 1) - 2) / .7)).reshape(v.shape)
    y = np.floor(8 * p + np.random.default_rng([sd, 6]).random(p.shape)); return dict(h=h, v=v.transpose(1, 0, 2).astype(np.int32), p=p.transpose(1, 0, 2).astype(np.float32), y=y.transpose(1, 0, 2).astype(np.int32))
def exact(j, E, K, arm="own"):
    """arm own: exact gradient; hostavg: the host replaces each hub by the mean over hubs"""
    lr = {("own", 1.25): .8, ("own", 0.): .4, ("hostavg", 0.): 1.6}[(arm, K)]; R = len(j["h"]); E = jnp.asarray(E); g = rw.own_grad(K, C); rw.field_f(16, K); G = (lambda h, x, y: g(None, h, x, y)[0]) if arm == "own" else (lambda h, x, y: d.exact_delta(h, x, y, K, True)[:, :48])
    @jax.jit
    def go(h, v, p, l):
        def st(h, a): vv, pp, ll = a; return h - ll * G(jnp.repeat(h, B_, 0), E[vv.ravel()], pp.ravel()).reshape(R, B_, 48).sum(1), None
        return jax.lax.scan(st, h, (v, p, l))[0]
    return np.asarray(go(jnp.asarray(j["h"], jnp.float32), j["v"], j["p"], jnp.asarray(np.clip(1 - np.arange(STEPS) / STEPS, 1e-2, 1) * lr, jnp.float32)))
def L(h, x, K): f = rw.field_f(16, K); return rw.logZ(rw.log_R(h, x, C) + f, K) - rw.logZ(jnp.zeros(16) + f, K)
_LJ = jax.jit(L, static_argnums=2)
def ev(h, x, K): rw.field_f(16, K); return np.asarray(_LJ(jnp.asarray(h, jnp.float32), jnp.asarray(x, jnp.float32), K))
def descend(H2, lp, K, starts=48):                                                # single-spin descent on -log sum_k p_k exp L(h_k,t)
    r = np.random.default_rng(0); N = len(H2); T = jnp.asarray(np.concatenate([r.choice([-1., 1.], (N, starts, 48)), np.sign(H2 + 1e-9)], 1), jnp.float32); FL = jnp.asarray(1 - 2 * np.eye(48), jnp.float32); Hj = jnp.asarray(H2, jnp.float32); lj = jnp.asarray(lp.T, jnp.float32); a, f = np.tanh(rw.J), rw.field_f(16, K)
    F = lambda t: jax.nn.logsumexp(rw.logZ(jnp.log1p(a * jnp.tanh(Hj)[:, None] * t[:, :, None]).reshape(*t.shape[:2], 2, 16, 3).sum(-1) + f, K) + lj[:, None], -1)
    @jax.jit
    def st(t): tt = t[:, :, None] * FL; f1 = F(tt.reshape(N, -1, 48)).reshape(N, -1, 48); return jnp.where((f1.max(-1) > F(t) + 1e-5)[..., None], jnp.take_along_axis(tt, f1.argmax(-1)[..., None, None], 2)[:, :, 0], t)
    for _ in range(80):
        T2 = st(T)
        if bool((T2 == T).all()): break
        T = T2
    v = np.asarray(jax.jit(F)(T)); T = np.asarray(T); return np.array([len(np.unique(t, axis=0)) for t in T]), T[np.arange(N), v.argmax(1)]
def naming(P, O, tag, right):                                                    # right(windows, perm) -> does the chosen name belong to the true sense, per occurrence
    a = P.pm(right(P.CW)); s5 = np.mean([P.pm(right(P.CW[p])) for p in P.P5], 0); far = P.pm(right(P.FW), P.fok); nr = P.pm(right(P.CW), P.fok); O.update({tag + "|true": a, tag + "|v2": a - s5, tag + "|near-far": nr - far}); print(f"{tag:44s} true {a.mean():.3f} shuffled {s5.mean():.3f} diff {np.mean(a - s5):+.3f} near-far {np.mean(nr - far):+.3f}  {time.time() - t0:.0f}s", flush=True)
def score(P, O, tag, H2, E, K, lab, minima=True):
    """valley naming + quality of one pair of rows per word"""
    pid = P.pid; I = np.arange(len(pid)); mE = E.mean(0); rn = np.linalg.norm(E[P.fit] - mE, axis=1).mean(); Gt = pool(E, P.ctx); mu = Gt.mean(0); cs = n(P.cm(Gt, lab) - mu) * rn; gx = lambda w: (n(pool(E, w) - mu) * rn).astype(np.float32); sg = np.sign(H2 + 1e-9); at = np.arctanh(sg * (1 - 1e-6)); dep = np.stack([[ev(H2[:, j], at[:, k], K) for k in (0, 1)] for j in (0, 1)]); b = np.zeros((2, P.NP))
    for _ in range(80): q = lse(dep + b[:, None]); b -= .5 * (q - q.mean(0))
    ct = n(E)[P.cand[:, :20]]; nm = np.stack([np.einsum("nd,nkd->nk", n(sg)[pid, k], ct).argmax(1) < 10 for k in (0, 1)], 1); O[tag + "|names differ"] = P.pm(nm[:, 0] != nm[:, 1]); sel = lambda g, x=2: (lambda l: l - lse(l))(np.stack([ev(cs[pid, k], x * g, K) for k in (0, 1)])); naming(P, O, "valley " + tag, lambda w: nm[I, lse((sel(gx(w)) + b[:, pid])[:, None] + dep[:, :, pid]).argmax(0)])
    near = gx(P.CW); lp = sel(near)
    if minima: sub = np.flatnonzero(I % 8 == 0); z = [descend(H2[pid[q]], (lp + b[:, pid])[:, q], K) for q in np.array_split(sub, -(-len(sub) // 400))]; cn, tb = [np.concatenate(x) for x in zip(*z)]; dv = sg[pid[sub], lse((lp + b[:, pid])[:, None] + dep[:, :, pid]).argmax(0)[sub]]; O[tag + "|minima"] = cn; O[tag + "|agree"] = (dv == tb).mean(1); print(f"  {tag}: >=2 minima {np.mean(cn >= 2):.3f} max {cn.max()} names differ {np.mean(nm[:, 0] != nm[:, 1]):.3f} descent agrees {np.mean((dv == tb).all(1)):.3f}", flush=True)
    JE = E[P.cand]; co = {s: np.stack([ev((H2[pid, k] * s)[:, None], JE, K) for k in (0, 1)]) for s in (.35, .5, .7, 1.)}; O[tag + "|M rows"] = P.cross({(x, s): P.per(lse(l_[:, :, None] + q)) for x in (1, 2, 3) for l_ in [sel(near, x)] for s, q in co.items()}); print(f"  {tag} quality M {O[tag + '|M rows'].mean():.3f}", flush=True)
def rivals(P, O, lab, spin):
    pid = P.pid; I = np.arange(len(pid)); al = np.setdiff1d(np.flatnonzero(ok), P.ban); c2 = n(P.cm(P.G200, lab) - P.m200); pick = lambda w: np.einsum("nd,nkd->nk", n(pool(p200, w) - P.m200), c2[pid]); A = pick(P.CW); soft = lambda b: 1 / (1 + np.exp(-np.clip(b * (A[:, 0] - A[:, 1]), -50, 50)))[:, None]
    for tn, T in (("spin", spin - spin.mean(0)), ("pca48", pca)):
        w1 = n((T[P.pr[:, 0]] + T[P.pr[:, 1]]) / 2); P2 = P.protos(T, lab, w1); c = n(T[P.cand]); cw = np.einsum("nd,nkd->nk", w1[pid], c); nm = np.stack([np.einsum("nd,nkd->nk", P2[pid, k], c[:, :20]).argmax(1) < 10 for k in (0, 1)], 1); naming(P, O, f"two vectors {tn}", lambda w: nm[I, pick(w).argmax(1)])
        for lam in (.25, .5, 1.): naming(P, O, f"addition {tn} x{lam}", lambda w: (cw[:, :20] + lam * np.einsum("nd,nkd->nk", n(pool(T, w)), c[:, :20])).argmax(1) < 10)
        gn = n(pool(T, P.CW)); cg = np.einsum("nd,nkd->nk", gn, c); fu = np.sort(w1 @ n(T[al]).T, 1)[:, ::-1][pid]; O[f"{tn}|M add"] = P.cross({l: P.per(cw + l * cg) for l in (0, .125, .25, .5, 1., 2.)}); O[f"{tn}|M shortlist"] = P.cross({(N, b): P.per(-np.logaddexp(0, -b * (cw - fu[:, N][:, None])) + 5 * cg) for N in (30, 100, 300, 600) for b in (10., 30., 100.)})
        O[f"{tn}|M two"] = P.cross({(b, l): P.per(np.einsum("nd,nkd->nk", n(soft(b) * P2[pid, 0] + (1 - soft(b)) * P2[pid, 1]) + l * gn, c)) for b in (2, 5, 10, 20, 1e4) for l in (0, .125, .25, .5)}); print("  quality", tn, {k: round(float(O[f"{tn}|M {k}"].mean()), 3) for k in ("add", "shortlist", "two")}, flush=True)
