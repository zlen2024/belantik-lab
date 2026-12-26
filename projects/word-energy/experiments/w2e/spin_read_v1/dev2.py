import sys; from search import *; from scipy.stats import spearmanr
U = fields(emb(0)); r = np.random.default_rng(21); u = U / np.linalg.norm(U, axis=1, keepdims=True); i = r.integers(0, 5000, 32768); j = r.integers(0, 5000, 32768); k = i != j; i, j = i[k], j[k]; cs = (u[i] * u[j]).sum(1); print("exact aux vs cosine", round(spearmanr(exact(U, U, i, j), cs)[0], 3), flush=True)
t = time.time(); print("1024 vs cosine", round(spearmanr(sampled(jax.random.key(3), U, U, i, j, 1024), cs)[0], 3), f"{time.time() - t:.0f}s", flush=True)
qs = r.choice(5000, 13, replace=False); t = time.time(); c1, top, o = search(jax.random.key(4), U, qs); tr = recall(U, qs, o)
ex = np.argsort(-exact(U, U, np.repeat(qs, 5000), np.tile(np.arange(5000), 13)).reshape(13, 5000) + 99. * (qs[:, None] == np.arange(5000)), 1)
print("recall@10: one stage 256", recall(U, qs, top)[0], "two stage", tr[0], "ceiling (exact counts)", recall(U, qs, ex)[0], "true top10 in shortlist", np.mean([len(set(a) & set(b)) / 10 for a, b in zip(tr[1], top)]), f"{time.time() - t:.0f}s")
