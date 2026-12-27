"""Deepest spin valley, with and without a per-word selector bias that equalises the two depths (no labels). Exact. K=1.25 pipeline and K=0 pipeline, rows from rows.py (seed 0, 'mean')."""
from rows import *
P5 = [np.random.default_rng(100 + i).permutation(len(pid)) for i in range(5)]; pm = lambda x: np.bincount(pid, x, NP) / np.bincount(pid, minlength=NP)
def rowname(H2, K): c = n(tab[K])[Cd[:, :20]]; t = n(np.sign(H2)); return np.stack([np.einsum("nd,nkd->nk", t[pid, k], c).argmax(1) < 10 for k in (0, 1)], 1)   # per occurrence: does valley k carry the TRUE sense's name
R2 = {}
for K in (1.25, 0.):
    z = np.load(T4 / f"plan/rows_mean_K{K}.npz"); H2, cs = z["H2"], z["cs"]; gx = 2 * (n(g[K] - G[K].mean(0)) * rn_[K]).astype(np.float32); nm = rowname(H2, K)
    t = np.sign(H2 + 1e-9); dep = lambda b: np.stack([lse(np.stack([ev(H2[:, j], np.arctanh(t[:, k] * (1 - 1e-6)), K) + (b[:, j] if b is not None else 0) for j in (0, 1)])) for k in (0, 1)], 1)
    b = np.zeros((NP, 2)); 
    for _ in range(60): d_ = dep(b); b -= .5 * (d_ - d_.mean(1, keepdims=True))
    print(f"K={K}: the two valleys carry different sense names in {np.mean(nm[:, 0] != nm[:, 1]):.3f} of occurrences; depth gap before {np.abs(np.diff(dep(None), axis=1)).mean():.2f} after bias {np.abs(np.diff(dep(b), axis=1)).mean():.2f}")
    for tag, bb in (("raw", np.zeros((NP, 2))), ("equal depth", b)):
        LL = {(j, k): (ev(H2[:, j], np.arctanh(t[:, k] * (1 - 1e-6)), K) + bb[:, j])[pid] for j in (0, 1) for k in (0, 1)}
        def deep(pr): lc = np.stack([ev(cs[pid, k], gx[pr], K) for k in (0, 1)]); lp = lc - lse(lc); D2 = np.stack([lse(np.stack([lp[j] + LL[(j, k)] for j in (0, 1)])) for k in (0, 1)], 1); w = D2.argmax(1); return nm[np.arange(len(w)), w], w
        r_, w = deep(slice(None)); S5 = np.mean([pm(deep(p)[0].astype(float)) for p in P5], 0); x = pm(r_.astype(float)); q = ci(x - S5); side = isA; sw = lambda w_: np.array([len(set(w_[pid == i])) > 1 for i in range(NP)]).mean()
        R2[(K, tag)] = x - S5; print(f"  {tag:12s} deepest valley true sense {x.mean():.3f} shuffled x5 {S5.mean():.3f} diff {np.mean(x - S5):+.3f} [{q[0]:+.3f},{q[1]:+.3f}]  pairs whose deepest valley moves between sentences {sw(w):.2f}")
q = R2[(1.25, "equal depth")] - R2[(0., "equal depth")]; print("chain pipeline minus K=0 pipeline", q.mean().round(3), ci(q).round(3))
print(round(time.time() - t0), "s")
