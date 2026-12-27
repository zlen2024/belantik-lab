"""Two field rows per word, one selector spin z: p(z=k|c) from the spin evidence of the context, S(v|w,c)=log sum_k p(k|c) exp L(h_k,v).
Exact. Sense rows come from label-free host k-means (labelled as such). argv: cluster space (pca48|pca200)."""
import sys, os; from pathlib import Path; T4 = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(T4 / "D"))
from rivals import *
cl = sys.argv[1]; T = E0; G = pool(T, ctx); g = pool(T, CW); mE = E.mean(0); f = alc(MC["spin"], T); ga = f(g); rn = np.linalg.norm(E0[fit], axis=1).mean(); c = n(T[Cd]); sc = lambda v: per(np.einsum("nd,nkd->nk", v, c))
M = 16; fl = rw.field_f(M, 1.25); f0 = rw.field_f(M, 0.)
def L(h, x, K, fr): return rw.logZ(rw.log_R(h, x, C) + fr, K) - rw.logZ(jnp.zeros(M) + fr, K)
LJ = jax.jit(L, static_argnums=2); ev = lambda h, x, K: np.asarray(LJ(jnp.asarray(h, jnp.float32), jnp.asarray(x, jnp.float32), K, fl if K else f0))
JE = E[Cd]; lse = lambda a: np.logaddexp(a[0], a[1]); acc = {}
for sd in (0, 1, 2, "ORACLE", "RANDOM"):
    lab = true.astype(int) if sd == "ORACLE" else np.random.default_rng(9).integers(0, 2, len(true)) if sd == "RANDOM" else Q[cl][sd]
    mm = lambda Z: np.stack([[Z[(pair == i) & (lab == k)].mean(0) if ((pair == i) & (lab == k)).any() else Z[pair == i].mean(0) for k in (0, 1)] for i in range(NP)])
    cen = mm(G); PF = f(cen.reshape(-1, 48)).reshape(NP, 2, 48); D_ = PF - PF.mean(1, keepdims=True); GM = n((T[PA] + T[PB]) / 2)[:, None] + D_ / np.linalg.norm(D_, axis=-1, keepdims=True).mean(); r_ = {}
    cs = n(cen - G.mean(0)) * rn; gx = {"raw": pool(E, CW), "centred": (n(g - G.mean(0)) * rn).astype(np.float32)}
    for pn, PP in (("occ", PF), ("mean", GM)):
        H2 = n(PP) * rn
        for K in (1.25, 0.):
            cand_ = {s_: np.stack([ev((H2[pid, k] * s_ + mE)[:, None], JE, K) for k in (0, 1)]) for s_ in (.35, .5, .7, 1.)}
            for sel, hs, xs in (("same rows select", H2, "raw"), ("context rows select", cs, "centred")):
                for nm, pr in (("", slice(None)), (" SHUFFLED", perm)):
                    if nm and (K == 0. or sel[0] == "s"): continue
                    gr = {}
                    for x in (1, 2, 3, 5, 8):
                        lc = np.stack([ev(hs[pid, k] + (mE if sel[0] == "s" else 0), x * gx[xs][pr], K) for k in (0, 1)]); lp = lc - lse(lc)
                        for s_, q in cand_.items(): gr[(x, s_)] = per(lse(lp[:, :, None] + q))
                    r_[f"{pn}: two rows K={K}, {sel}{nm}"] = gr
        r_[f"{pn}: two rows, no context"] = {s_: per(lse(q)) for s_, q in cand_.items()}
        a = np.stack([(n(PP)[pid, k] * n(g - G.mean(0))).sum(-1) for k in (0, 1)], 1); r_[f"{pn}: host softmax same rows"] = {(b, l): sc(n(soft(a, b) * n(PP)[pid, 0] + (1 - soft(a, b)) * n(PP)[pid, 1]) + l * n(ga)) for b in BE for l in (0, .25, .5)}
    for k, v in r_.items(): acc.setdefault(k, {})[sd] = cross(v)
for k, v in acc.items():
    avg(f"{k}", [v[x][0] for x in (0, 1, 2)]); print("      chosen", v[0][1]); [show(f"      {x}", v[x][0]) for x in ("ORACLE", "RANDOM")]
print("--- paired M differences"); O = dict(np.load(H / "res_rivals_spin.npz")) | dict(np.load(H / "res_rivals_pca48.npz")) | dict(np.load(H / f"res_gate_{'pca200' if cl=='pca200' else 'pca48'}.npz"))
for pn, wn, fn in (("occ", "occurrences only", "fitted"), ("mean", "given mean field", "fitted + given mean")):
    b = RES[f"{pn}: two rows K=1.25, context rows select"]
    riv = {k: v for k, v in RES.items() if k.startswith(pn)} | {k: O[k] for k in (f"spin: add mapped context, {wn}", f"spin: add context, {wn}", f"pca48: add mapped context, {wn}", f"spin: 2 proto {fn}, soft, clusters {cl}", f"pca48: 2 proto {fn}, soft, clusters {cl}", f"blocks {fn}, {cl}: ladder K=1.25") if k in O}
    for k, v in riv.items(): x = (b - v)[:, :2].mean(1); q_ = ci(x); print(f" {pn}: K=1.25 context-rows minus {k:56s} rival M {v[:, :2].mean():.3f} diff {x[has].mean():+.3f} [{q_[0]:+.3f},{q_[1]:+.3f}]")
np.savez(T4 / f"H/res_wide_{cl}.npz", **RES); print(round(time.time() - t0), "s")
