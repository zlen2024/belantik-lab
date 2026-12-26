"""D1: two field rows per word trained from random by the distill rule (exact gradient); does the sentence decide which spin valley is deepest?  python d1.py <seed>"""
import sys; from pathlib import Path; H1 = Path(__file__).resolve().parent; sys.path.insert(0, str(H1.parents[2] / ".tmp/tracks4/plan"))
import rows as R; from rows import *
sd = int(sys.argv[1]); fz = np.load(H1 / "runs/far_dev.npz"); FARW = np.full((len(s), 17), V); FARW[:, :16] = clean(fz["ctx"].astype(int)); fok = fz["ok"]
ld = lambda a, K: (lambda e: e * (2. ** -13 if abs(e).max() > 50 else 1))(np.load(W1 / f"final_{a}_K{K}_J1.0_gnews+v3_s{sd}.npy").astype(np.float32))
PIPE = {"K1.25": (1.25, ld("reads", 1.25), rw.own_grad(1.25, C), .8), "K0": (0., ld("reads", 0.), rw.own_grad(0., C), .4), "K0 host average": (0., ld("hostavg", 0.), lambda _, h, g, y: (d.exact_delta(h, g, y, 0., True)[:, :48],), 1.6)}
lab = Q["pca200"][sd]; mm = lambda Z: np.stack([[Z[(pair == i) & (lab == k)].mean(0) for k in (0, 1)] for i in range(NP)])
P5 = [np.random.default_rng(100 + i).permutation(len(pid)) for i in range(5)]; cnt_ = np.bincount(pid, minlength=NP); pm = lambda x, m=None: np.bincount(pid, x if m is None else x * m, NP) / np.maximum(cnt_ if m is None else np.bincount(pid, m, NP), 1)
PF = f(mm(Gp).reshape(-1, 48)).reshape(NP, 2, -1); D_ = PF - PF.mean(1, keepdims=True); PT = n(n((X[PA] + X[PB]) / 2)[:, None] + D_ / np.linalg.norm(D_, axis=-1, keepdims=True).mean()); O = {}; IDX = np.arange(len(pid))
def record(tag, right, far):       # right(perm or slice) -> bool per occurrence; far() -> bool per occurrence
    a = pm(right(slice(None)).astype(float)); s5 = np.mean([pm(right(p).astype(float)) for p in P5], 0); m = fok.astype(float); nf = pm(right(slice(None)).astype(float), m) - pm(far().astype(float), m); O[tag + "|true"] = a; O[tag + "|v2"] = a - s5; O[tag + "|near-far"] = nf; O[tag + "|far"] = pm(far().astype(float), m); print(f"{tag:46s} true {a.mean():.3f} shuffled {s5.mean():.3f} diff {np.mean(a - s5):+.3f} near-far {nf.mean():+.3f}", flush=True)
for tag, (K, E_, own_, lr) in PIPE.items():
    R.tab = {K: E_}; R.own = {K: own_}; H2 = R.train(PT.reshape(NP * 2, -1), K, sd, lr=lr).reshape(NP, 2, 48); mE = E_.mean(0); rn1 = np.linalg.norm(E_[fit] - mE, axis=1).mean(); Gt = pool(E_, ctx); mu = Gt.mean(0); cs = n(mm(Gt) - mu) * rn1; gx = lambda w: (n(pool(E_, w) - mu) * rn1).astype(np.float32); near, far_ = gx(CW), gx(FARW); O[tag + "|H2"] = H2; O[tag + "|cs"] = cs
    sg = np.sign(H2 + 1e-9); at = np.arctanh(sg * (1 - 1e-6)); dep = np.stack([[ev(H2[:, j], at[:, k], K) for k in (0, 1)] for j in (0, 1)]); b = np.zeros((2, NP)); lse2 = lambda z: np.logaddexp(z[0], z[1])
    for _ in range(80): q_ = lse2(dep + b[:, None]); b -= .5 * (q_ - q_.mean(0))                        # equal depth, no labels
    gap = np.abs(np.diff(lse2(dep + b[:, None]), axis=0)).mean(); O[tag + "|bias"] = b
    ct = n(E_)[Cd[:, :20]]; nm = np.stack([np.einsum("nd,nkd->nk", n(sg)[pid, k], ct).argmax(1) < 10 for k in (0, 1)], 1); O[tag + "|names differ"] = pm((nm[:, 0] != nm[:, 1]).astype(float))
    sel = lambda g_, x=2: (lambda l: l - lse(l))(np.stack([ev(cs[pid, k], x * g_, K) for k in (0, 1)]))
    deep = lambda lp: lse2((lp + b[:, pid])[:, None] + dep[:, :, pid]).argmax(0); rt = lambda g_: nm[IDX, deep(sel(g_))]
    record("valley " + tag, lambda p: rt(near[p]), lambda: rt(far_))
    sub = np.flatnonzero(IDX % 8 == 0); lp = sel(near); cn, tb, it = R.descend(H2[pid[sub]], (lp + b[:, pid])[:, sub], K); dv = sg[pid[sub], deep(lp)[sub]]; ag = (np.where(dv == 0, 1, dv) == tb).mean(1); O[tag + "|minima"] = cn; O[tag + "|agree"] = ag
    print(f"  {tag}: >=2 minima {np.mean(cn >= 2):.3f} max {cn.max()} steps {it}; valley names differ {np.mean(nm[:, 0] != nm[:, 1]):.3f}; depth gap {gap:.3f}; spins shared by the found deepest minimum and sign(h) {ag.mean():.3f} exact {np.mean(ag == 1):.3f}", flush=True)
    JE = E_[Cd]; gr = {}
    for x_ in (1, 2, 3):
        l_ = sel(near, x_)
        for s_ in (.35, .5, .7, 1.): gr[(x_, s_)] = per(lse2(l_[:, :, None] + np.stack([ev((H2[pid, k] * s_)[:, None], JE, K) for k in (0, 1)])))
    O[tag + "|M rows"] = cross(gr)[0]; show(f"  {tag} rows, quality", O[tag + "|M rows"])
al = np.setdiff1d(np.flatnonzero(ok), ban); g200 = pcaT(200); G2 = pool(g200, ctx); m2 = G2.mean(0); c200 = n(mm(G2) - m2); s2 = lambda w: np.einsum("nd,nkd->nk", n(pool(g200, w) - m2), c200[pid])
A_near, A_far = s2(CW), s2(FARW)
for tn, T in (("spin", PIPE["K1.25"][1] - PIPE["K1.25"][1].mean(0)), ("pca48", pca)):
    ft = alc(MC["pca48"], T); P2 = ft(mm(Gp).reshape(-1, 48)).reshape(NP, 2, 48); Dd = P2 - P2.mean(1, keepdims=True); w1 = n((T[PA] + T[PB]) / 2); P2 = n(w1[:, None] + Dd / np.linalg.norm(Dd, axis=-1, keepdims=True).mean()); c = n(T[Cd]); gn, gf = n(pool(T, CW)), n(pool(T, FARW)); cw = np.einsum("nd,nkd->nk", w1[pid], c); fu = np.sort(w1 @ n(T[al]).T, 1)[:, ::-1][pid]
    nm = np.stack([np.einsum("nd,nkd->nk", P2[pid, k], c[:, :20]).argmax(1) < 10 for k in (0, 1)], 1)
    alt = lambda w: np.einsum("nd,nkd->nk", n(pool(g200, w) - m2), c200[pid]).argmax(1); record(f"two vectors {tn}, chosen by host", lambda p: nm[IDX, alt(CW[p])], lambda: nm[IDX, alt(FARW)])
    for lam in (.25, .5, 1.): fn = lambda g_, lam=lam: (cw[:, :20] + lam * np.einsum("nd,nkd->nk", g_, c[:, :20])).argmax(1) < 10; record(f"addition {tn} x{lam}", lambda p: fn(gn[p]), lambda: fn(gf))
    cg = np.einsum("nd,nkd->nk", gn, c); O[f"{tn}|M add"] = cross({l: per(cw + l * cg) for l in LAM})[0]; O[f"{tn}|M shortlist"] = cross({(N, b_): per(-np.logaddexp(0, -b_ * (cw - fu[:, N][:, None])) + 5 * cg) for N in (30, 100, 300, 600) for b_ in (10., 30., 100.)})[0]
    O[f"{tn}|M two"] = cross({(be, l): per(np.einsum("nd,nkd->nk", n(soft(A_near, be) * P2[pid, 0] + (1 - soft(A_near, be)) * P2[pid, 1]) + l * gn, c)) for be in BE for l in (0, .125, .25, .5)})[0]
    for k in ("add", "shortlist", "two"): show(f"  {tn} {k}, quality", O[f"{tn}|M {k}"])
np.savez(H1 / f"runs/d1_s{sd}.npz", **O); print(round(time.time() - t0), "s")
