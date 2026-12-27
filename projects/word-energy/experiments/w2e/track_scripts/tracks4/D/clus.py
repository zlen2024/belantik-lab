"""k-means (k = 2, cosine, 4 restarts, 3 seeds) on pooled training contexts of each merged pseudo-word. No identities used; purity only scores."""
from lib import *
q = np.load(H / "occ.npz"); ctx, pair, true = q["ctx"].astype(int), q["pair"].astype(int), q["isA_SCORE_ONLY"]
def km(Z, r, R=4, it=15):
    c = Z[r.integers(0, len(Z), (R, 2))]                                        # R,2,D
    for _ in range(it): l = np.einsum("nd,rkd->rnk", Z, c).argmax(-1); c = np.stack([n(np.stack([(l == k).astype(np.float32) @ Z]).squeeze(0)) for k in (0, 1)], 1)
    v = np.einsum("nd,rkd->rnk", Z, c).max(-1).sum(-1); b = v.argmax(); return np.einsum("nd,kd->nk", Z, c[b]).argmax(-1)
out = dict(np.load(H / "labels.npz")) if (H / "labels.npz").exists() else {}
for nm, T in (("spin", E0), ("pca48", pca), ("pca200", pcaT(200))):
    if nm not in sys.argv: continue
    G = pool(T, ctx); mu = G.mean(0); Z = n(G - mu); L = np.zeros((3, len(Z)), np.uint8)
    for sd in range(3):
        for i in range(NP): m = pair == i; L[sd, m] = km(Z[m], np.random.default_rng([sd, i]))
        pu, bal = [], []; maj = []; 
        for i in range(NP):
            m = pair == i; t, l = true[m], L[sd, m]; pu.append(max((t == l).mean(), (t != l).mean())); a = l[t].mean() if t.any() else .5; b = l[~t].mean() if (~t).any() else .5; bal.append(.5 + abs(a - b) / 2); maj.append(max(t.mean(), 1 - t.mean()))
        pu, bal, maj = map(np.array, (pu, bal, maj)); print(f"{nm} seed {sd} purity {pu.mean():.3f} (majority class {maj.mean():.3f}) balanced {bal.mean():.3f} | balanced by majority share <.65: {bal[maj < .65].mean():.3f} (n={sum(maj < .65)}), .65-.8: {bal[(maj >= .65) & (maj < .8)].mean():.3f} ({sum((maj >= .65) & (maj < .8))}), >=.8: {bal[maj >= .8].mean():.3f} ({sum(maj >= .8)})", round(time.time() - t0), flush=True)
    out[nm] = L; out[nm + "_bal"] = bal; print("  between-seed agreement", np.mean([max((L[0, pair == i] == L[1, pair == i]).mean(), 1 - (L[0, pair == i] == L[1, pair == i]).mean()) for i in range(NP)]).round(3))
out["maj"] = maj; np.savez(H / "labels.npz", **out)
