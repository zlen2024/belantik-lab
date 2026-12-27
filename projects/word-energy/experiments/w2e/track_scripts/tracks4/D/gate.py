"""Fallback of the plan: the host puts two label-free prototypes in the two wheel blocks of ONE spin row. Exact scores (transfer matrix), no THRML sampling."""
from rivals import *
import sys; cl = sys.argv[1]; tn, T = "spin", E0; G = pool(T, ctx); g = pool(T, CW); mu = G.mean(0); mE = E.mean(0); f = alc(MC[tn], T); ga = f(g); c = n(T[Cd]); sc = lambda v: per(np.einsum("nd,nkd->nk", v, c))
Tc = dict(spin=E0, pca48=pca)[cl] if cl != "pca200" else pcaT(200); Gc = pool(Tc, ctx); mask = np.repeat(np.arange(16) < 8, 3); rn = np.linalg.norm(E0[fit], axis=1).mean(); gE = pool(E, CW); JE = jnp.asarray(E[Cd])
run = lambda F, w, x, K: np.asarray(F(jnp.asarray(w[:, None]), jnp.asarray(x[:, None]), jnp.asarray(w[:, None]), JE, K)); CX = (1, 2, 3, 5); acc = {}
for sd in (0, 1, 2, "ORACLE", "RANDOM"):
    L = true.astype(int) if sd == "ORACLE" else np.random.default_rng(9).integers(0, 2, len(true)) if sd == "RANDOM" else Q[cl][sd]; mm = lambda Z: np.stack([[Z[(pair == i) & (L == k)].mean(0) if ((pair == i) & (L == k)).any() else Z[pair == i].mean(0) for k in (0, 1)] for i in range(NP)])
    if sd in (0, 1, 2): cc = mm(Gc); dg = np.einsum("nd,nkd->nk", n(pool(Tc, CW) - Gc.mean(0)), n(cc - Gc.mean(0))[pid]); acc.setdefault("selection accuracy on DEV, best label match", []).append(np.mean([max(x := ((dg[pid == i].argmax(1) == 0) == isA[pid == i]).mean(), 1 - x) for i in np.flatnonzero(has)]))
    PF = f(mm(G).reshape(-1, 48)).reshape(NP, 2, 48); D_ = PF - PF.mean(1, keepdims=True); GM = n((T[PA] + T[PB]) / 2)[:, None] + D_ / np.linalg.norm(D_, axis=-1, keepdims=True).mean()
    for pn, PP in (("fitted", PF), ("fitted + given mean", GM)):
        full = (n(PP) * rn).astype(np.float32); w0 = np.where(mask, full[:, 0], full[:, 1])[pid]; r_ = {}
        r_["one row, no context"] = {0: sc(w0)}; r_["one row, add context"] = {l: sc(n(w0) + l * n(g)) for l in LAM}; r_["one row, add mapped context"] = {l: sc(n(w0) + l * n(ga)) for l in LAM}
        a = np.stack([(n(w0 * mk) * n(gg * mk)).sum(-1) for mk in (mask, ~mask) for gg in (g - mu,)], 1); r_["host gate two blocks"] = {be: sc(2 * (soft(a, be) * w0 * mask + (1 - soft(a, be)) * w0 * ~mask)) for be in BE}
        lg = {(s_, x): (w0 * s_ + mE).astype(np.float32) for s_ in (1., 1.5) for x in CX}
        r_["ladder K=1.25"] = {k: per(run(LF, w, k[1] * gE, 1.25)) for k, w in lg.items()}; r_["shared hub K=0"] = {k: per(run(SF, w, k[1] * gE, 0.)) for k, w in lg.items()}; r_["ladder K=1.25, context SHUFFLED"] = {k: per(run(LF, w, k[1] * gE[perm], 1.25)) for k, w in lg.items()}
        for k, v in r_.items(): acc.setdefault((pn, k), {})[sd] = cross(v)
print(f"selection accuracy on DEV {np.round(acc.pop('selection accuracy on DEV, best label match'), 3)} (best of the two label matches per pair, so optimistic)")
for (pn, k), v in acc.items():
    avg(f"blocks {pn}, {cl}: {k}", [v[x][0] for x in (0, 1, 2)]); print("      chosen", v[0][1])
    for x in ("ORACLE", "RANDOM"): show(f"      same, {x} clusters", v[x][0])
print("--- paired differences, bootstrap over pairs")
R0 = dict(np.load(H / "res_rivals_spin.npz")); old = {k: v for k, v in R0.items() if k.startswith("spin: add") and "SHUF" not in k}
for pn in ("fitted", "fitted + given mean"):
    b = RES[f"blocks {pn}, {cl}: ladder K=1.25"]
    for k, v in list(RES.items()) + list(old.items()):
        if (k.startswith(f"blocks {pn},") or k in old) and "ladder K=1.25" != k[-13:]: x = (b - v)[:, :2].mean(1); q_ = ci(x); print(f"  ladder({pn}) - {k:62s} {x[has].mean():+.3f} [{q_[0]:+.3f},{q_[1]:+.3f}]")
np.savez(H / f"res_gate_{cl}.npz", **RES); print(round(time.time() - t0), "s")
