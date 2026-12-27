"""Vector rivals. Settings chosen on half of the DEV pairs, scored on the other half, both ways."""
from lib import *
from concurrent.futures import ThreadPoolExecutor
q = np.load(H / "occ.npz"); ctx, pair, true = q["ctx"].astype(int), q["pair"].astype(int), q["isA_SCORE_ONLY"]; Q = np.load(H / "labels.npz"); MC = np.load(MCF)
fit = np.flatnonzero(ok & (np.arange(V) >= 100) & ~np.isin(np.arange(V), np.r_[PA, PB])); wt = np.log(cnt[fit])
def alc(Mx, T):                                    # ridge map mean context -> table row, fitted on words outside the panel; ridge by 5-fold on those words
    A = np.c_[Mx[fit], np.full(len(fit), .1)].astype(np.float64); Y = T[fit].astype(np.float64); f = np.arange(len(fit)) % 5; best = None
    for l in 10. ** np.arange(-5, 1):
        e = [np.mean((n(A[f == k] @ np.linalg.solve((A[f != k].T * wt[f != k]) @ A[f != k] + l * np.trace(A.T @ A) / A.shape[1] * np.eye(A.shape[1]), (A[f != k].T * wt[f != k]) @ Y[f != k])) * n(Y[f == k])).sum(1)) for k in range(5)]; best = max(best or (-9, 0), (np.mean(e), l))
    l = best[1]; M = np.linalg.solve((A.T * wt) @ A + l * np.trace(A.T @ A) / A.shape[1] * np.eye(A.shape[1]), (A.T * wt) @ Y).astype(np.float32); print("  a-la-carte map: held-out cosine", round(best[0], 3), "ridge", l); return lambda G: np.c_[G, np.full(len(G), .1, np.float32)] @ M
LAM = (0, .125, .25, .5, 1., 2.); BE = (2, 5, 10, 20, 1e4); MU = (.5, 1, 2)
def soft(a, be): return 1 / (1 + np.exp(-np.clip(be * (a[:, 0] - a[:, 1]), -50, 50)))[:, None]
RES = {}
def out(name, grid, quiet=False): p, ch = cross(grid); RES[name] = p; quiet or show(name, p, ch); return p
def avg(name, ps): p = np.mean(ps, 0); RES[name] = p; m = [x[has][:, :2].mean() for x in ps]; show(name, p, f"seeds {np.round(m, 3)}")
if __name__ == "__main__":
    for tn, T in (("spin", E0), ("pca48", pca)):
        if tn != sys.argv[1]: continue
        print("=====", tn, "table"); G = pool(T, ctx); g = pool(T, CW); mu = G.mean(0); c = n(T[Cd]); f = alc(MC[tn], T); sc = lambda v: per(np.einsum("nd,nkd->nk", v, c)); W_ = ((T[PA] + T[PB]) / 2)[pid]
        cen = np.stack([G[pair == i].mean(0) for i in range(NP)]); w1 = f(cen)[pid]; ga = f(g); gd = n(g - mu)
        for wn, w in (("given mean field", W_), ("occurrences only", w1)):
            out(f"{tn}: no context, {wn}", {0: sc(w)}); out(f"{tn}: add context, {wn}", {l: sc(n(w) + l * n(g)) for l in LAM}); out(f"{tn}: add mapped context, {wn}", {l: sc(n(w) + l * n(ga)) for l in LAM})
            out(f"{tn}: add mapped, SHUFFLED, {wn}", {l: sc(n(w) + l * n(ga[perm])) for l in LAM[1:]})
        for cl in ("spin", "pca48", "pca200"):
            if cl not in sys.argv[2:]: continue
            Tc = dict(spin=E0, pca48=pca, pca200=None)[cl]; Tc = pcaT(200) if Tc is None else Tc; Gc = pool(Tc, ctx); m2 = Gc.mean(0); gc = n(pool(Tc, CW) - m2); acc = {}
            for sd in (0, 1, 2, "ORACLE", "RANDOM"):
                L = true.astype(int) if sd == "ORACLE" else np.random.default_rng(9).integers(0, 2, len(true)) if sd == "RANDOM" else Q[cl][sd]; mm = lambda Z: np.stack([[Z[(pair == i) & (L == k)].mean(0) if ((pair == i) & (L == k)).any() else Z[pair == i].mean(0) for k in (0, 1)] for i in range(NP)])
                sel = n(mm(Gc) - m2)[pid]; a = (sel * gc[:, None]).sum(-1); PC = mm(G); PF = f(PC.reshape(-1, T.shape[1])).reshape(PC.shape); D_ = PF - PF.mean(1, keepdims=True)
                mix = lambda Pk, be: soft(a, be) * Pk[pid, 0] + (1 - soft(a, be)) * Pk[pid, 1]
                for nm, prot in (("centroid", {0: n(PC)}), ("fitted", {0: n(PF)}), ("fitted + given mean", {m: n(n((T[PA] + T[PB]) / 2)[:, None] + m * D_ / np.linalg.norm(D_, axis=-1, keepdims=True).mean()) for m in MU})):
                    for hard in ((False, True) if nm != "centroid" else (False,)):
                        gr = {(m, be, l): sc(n(mix(p, be)) + l * n(ga)) for m, p in prot.items() for be in ((1e4,) if hard else BE[:4]) for l in LAM}; acc.setdefault((nm, "hard" if hard else "soft"), {})[sd] = cross(gr)
            for (nm, h_), v in acc.items():
                avg(f"{tn}: 2 proto {nm}, {h_}, clusters {cl}", [v[k][0] for k in (0, 1, 2)]); print("      chosen", v[0][1])
                for k in ("ORACLE", "RANDOM"): show(f"      same, {k} clusters", v[k][0])
        np.savez(H / f"res_rivals_{tn}.npz", **RES); print(round(time.time() - t0), "s")
