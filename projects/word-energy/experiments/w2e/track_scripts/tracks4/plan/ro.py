"""Why do trained rows (.723) lose to mapped rows (.751)? Readout form and amount of training. Condition 'mean', seed 0-1, rows trained at K=1.25."""
from rows import *
lb = Q["pca200"]; mm = lambda Z, lab: np.stack([[Z[(pair == i) & (lab == k)].mean(0) for k in (0, 1)] for i in range(NP)]); acc = {}; K = 1.25; mE = tab[K].mean(0); JE = tab[K][Cd]
def rowsfor(PT, sd, steps, lr): return train(PT.reshape(NP * 2, -1), K, sd, steps=steps, lr=lr).reshape(NP, 2, 48)
for sd in (0, 1):
    PF = f(mm(Gp, lb[sd]).reshape(-1, 48)).reshape(NP, 2, -1); D_ = PF - PF.mean(1, keepdims=True); PT = n(n((X[PA] + X[PB]) / 2)[:, None] + D_ / np.linalg.norm(D_, axis=-1, keepdims=True).mean()); cs = n(mm(G[K], lb[sd]) - G[K].mean(0)) * rn_[K]; gx = (n(g[K] - G[K].mean(0)) * rn_[K]).astype(np.float32)
    for tn, st, lr in (("240x8 lr.8", 240, .8), ("960x8 lr.8", 960, .8), ("960x8 lr.2", 960, .2)):
        H2 = rowsfor(PT, sd, st, lr); np.save(T4 / f"plan/H2_{st}_{lr}_s{sd}.npy", H2)
        for form in ("scaled", "centred"):
            for Kr in (1.25, 0.):
                lc = {x: (lambda q: q - lse(q))(np.stack([ev(cs[pid, k], x * gx, Kr) for k in (0, 1)])) for x in (1, 2, 3)}; gr = {}
                for s_ in (.35, .5, .7, 1.):
                    R_ = H2 * s_ if form == "scaled" else (H2 - mE) * s_ + mE; q = np.stack([ev(R_[pid, k][:, None], JE, Kr) for k in (0, 1)])
                    for x, l_ in lc.items(): gr[(x, s_)] = per(lse(l_[:, :, None] + q))
                acc.setdefault(f"{tn} {form} readout K={Kr}", {})[sd] = cross(gr)
for k, v in acc.items(): avg(k, [v[x][0] for x in v]); print("      chosen", v[0][1], flush=True)
print(round(time.time() - t0), "s")
