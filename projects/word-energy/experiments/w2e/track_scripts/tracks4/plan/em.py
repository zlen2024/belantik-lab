"""Can the spin model find the senses? Hard EM on spin evidence (exact): row k=1,2 per pseudo-word, E step argmax L(row_k, context), M step ascends L of the chosen contexts. Plus Track F shortlist on panel C."""
from rows import *
bal = lambda lab: np.mean([(lambda p: max(p, 1 - p))(np.mean([np.mean(lab[(pair == i) & true] == 1), np.mean(lab[(pair == i) & ~true] == 0)])) for i in range(NP)])
true = true.astype(bool); print("host k-means balanced purity", {c: [round(bal(Q[c][s_]), 3) for s_ in range(3)] for c in ("spin", "pca48", "pca200")}); lab_ = {}
for K in (1.25, 0.):
    mu = G[K].mean(0); Z = (n(G[K] - mu) * rn_[K]).astype(np.float32); idx = [np.flatnonzero(pair == i) for i in range(NP)]; m_ = min(map(len, idx)); I = np.stack([np.random.default_rng(i).permutation(j)[:m_] for i, j in enumerate(idx)]); ZZ = jnp.asarray(Z[I])
    Lp = lambda h, z: L(h[:, :, None], z[:, None], K)          # (pairs, 2, contexts)
    def step(h, a):
        ky, l = a; j = jax.random.choice(ky, m_, (256,), replace=False); z = ZZ[:, j]; s_ = Lp(h, z); s_ = s_ - s_.mean(-1, keepdims=True); w = jax.nn.one_hot(s_.argmax(1), 2, axis=1)     # hard, host subtracts each row's mean evidence (balance)
        d = jax.grad(lambda h: (Lp(h, z) * w).sum(-1).sum() / 256)(h); return jnp.clip(h + l * d, -2.4, 2.4), None
    run = jax.jit(lambda h, k: jax.lax.scan(step, h, (jax.random.split(k, 300), jnp.linspace(3., .3, 300)))[0])
    for sd in range(3):
        h = run(jax.random.normal(jax.random.key(sd), (NP, 2, 48)) * .3, jax.random.key(10 + sd)); s_ = np.stack([ev(np.asarray(h)[pair, k], Z, K) for k in (0, 1)], 1); mr = np.stack([s_[pair == i].mean(0) for i in range(NP)]); lab = (s_ - mr[pair]).argmax(1); lab_[(K, sd)] = lab; print(f"spin hard EM K={K} seed {sd}: balanced purity {bal(lab):.3f}  smaller cluster {np.mean([min(lab[pair == i].mean(), 1 - lab[pair == i].mean()) for i in range(NP)]):.2f} {time.time() - t0:.0f}s", flush=True)
np.savez(T4 / "plan/em_labels.npz", **{f"K{k}_s{s_}": v for (k, s_), v in lab_.items()})
al = np.setdiff1d(np.flatnonzero(ok), ban)
for tn, T in (("spin", E0), ("pca48", pca), ("teacher", X)):
    fm = alc(MC["pca48"], T); wo = fm(np.stack([Gp[pair == i].mean(0) for i in range(NP)]))
    for wn, w0 in (("occ", wo), ("mean", (n(T[PA]) + n(T[PB])) / 2)):
        w = n(w0)[pid]; c = n(T[Cd]); g_ = n(pool(T, CW)); cg, cw = np.einsum("nd,nkd->nk", g_, c), np.einsum("nd,nkd->nk", w, c); fu = np.sort(n(w0) @ n(T[al]).T, 1)[:, ::-1][pid]
        out(f"SHORTLIST {tn} {wn}", {(N, b): per(-np.logaddexp(0, -b * (cw - fu[:, N][:, None])) + 5 * cg) for N in (30, 100, 300, 600) for b in (10., 30., 100.)}); out(f"  add {tn} {wn}", {l: per(cw + l * cg) for l in LAM})
np.savez(T4 / "plan/res_em.npz", **RES); print(round(time.time() - t0), "s")
