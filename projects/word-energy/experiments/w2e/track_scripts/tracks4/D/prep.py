"""tok_train -> contexts of every pseudo-word (merged occurrences, natural ratio, at most 3000) and mean context of every word (for the a-la-carte map)."""
from lib import *
T = np.asarray(np.memmap(Dt / "tok_train.bin", np.uint16, "r")); N = len(T); good = np.r_[np.where((np.arange(V) >= 100) & ok, np.arange(V), V), np.full(65536 - V, V)].astype(np.int32)
pp = np.full(65536, -1, np.int16); pp[PA] = np.arange(NP); pp[PB] = np.arange(NP); q = pp[T]; pos = np.flatnonzero(q >= 0); pos = pos[(pos > 8) & (pos < N - 9)]; q = q[pos]; r = np.random.default_rng(11); o = r.permutation(len(pos)); pos, q = pos[o], q[o]
keep = np.concatenate([np.flatnonzero(q == i)[:3000] for i in range(NP)]); pos, q = pos[keep], q[keep]; ctx = np.stack([good[T[pos + k]] for k in range(-8, 9) if k], 1); m = (ctx == PA[q][:, None]) | (ctx == PB[q][:, None]); ctx[m] = V; g = (ctx < V).sum(1) >= 3
np.savez(H / "occ.npz", ctx=ctx[g].astype(np.uint16), pair=q[g].astype(np.uint8), isA_SCORE_ONLY=(T[pos] == PA[q])[g]); print("occurrences", g.sum(), "per pair", np.percentile(np.bincount(q[g], minlength=NP), [0, 25, 50, 100]), round(time.time() - t0), flush=True)
r2 = np.random.default_rng(12); G = good[T]; ce = np.flatnonzero((T < V) & (T >= 100))
cc = np.zeros(V * (V + 1), np.float32)
for k in range(-8, 9):
    if k == 0: continue
    c = ce[(ce + k >= 0) & (ce + k < N)]
    for i in range(0, len(c), 6_000_000): j = c[i:i + 6_000_000]; np.add.at(cc, T[j].astype(np.int64) * (V + 1) + G[j + k], np.float32(1))
    print(k, round(time.time() - t0), flush=True)
    if time.time() - t0 > 240: print("stopped at offset", k); break
cc = cc.reshape(V, V + 1)[:, :V]; np.fill_diagonal(cc, 0); cc *= IDF; cc /= np.maximum(cc.sum(1, keepdims=True), 1e-9)
np.savez(H / "mean_ctx.npz", spin=cc @ E0, pca48=cc @ pca, pca200=cc @ pcaT(200)); print("done", round(time.time() - t0))
