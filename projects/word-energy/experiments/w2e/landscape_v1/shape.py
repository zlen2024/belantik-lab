"""Exploratory, DEV-type measure: does the SHAPE of the landscapes carry meaning? Two words are close when their energies agree over the same 4,096 random spin patterns. Judge: held teacher cosine (Google News), not a human benchmark."""
from landscape import *; from scipy.stats import spearmanr
S = Path(H.parent / "sgns_vocab5k_v1/runs"); T = np.load(H.parent / "sgns_distill_v1/runs/teacher.npz"); W = T["words"][:5000].tolist(); ok = T["gnews_ok"][:5000]; g = T["gnews"][:5000].astype(np.float32); un = lambda x: x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9); g = un(g - g[ok].mean(0))
r = np.random.default_rng(3); t = jnp.asarray(r.choice([-1., 1.], (4096, 48)), jnp.float32); qs = r.choice(np.where(ok)[0], 300, replace=False); oth = np.where(ok)[0]
def shape(h, K): f = jax.jit(jax.vmap(lambda x: energy(x[None], t, K))); E = np.concatenate([np.asarray(f(jnp.asarray(h[a:a + 250]))) for a in range(0, len(h), 250)]); return un(E - E.mean(1, keepdims=True))
def rep(n, v):
    s = v[qs] @ v[oth].T; c = g[qs] @ g[oth].T; self_ = qs[:, None] == oth; s[self_] = c[self_] = -9; a = np.argsort(-s, 1)[:, :10]; b = np.argsort(-c, 1)[:, :10]; print(f"{n:34s} rho {spearmanr(s[~self_], c[~self_])[0]:.3f} recall@10 {np.mean([len(set(x) & set(y)) / 10 for x, y in zip(a, b)]):.3f}", flush=True)
for K in (1.25, 0.):
    e = np.load(S / f"reads_D48_K{K}_J1.0_st-14.0_p4792320_s0.npz")["emb"][0].astype(np.float32) * 2. ** -14; e = e - 0
    for nm, h in (("centre", e[0]), ("centre + context, centred", (lambda u: un(u - u.mean(0)) * .8 * 48 ** .5)(e[0] + e[1]))):
        L = shape(h, K); rep(f"K={K} {nm}: cosine", un(h - h.mean(0))); rep(f"K={K} {nm}: landscape", L); L = un(L - L.mean(0)); rep(f"K={K} {nm}: landscape, centred", L)
    if K:
        for q in ("money", "car", "river", "king", "music", "doctor"): s = L @ L[W.index(q)]; print(q, [W[i] for i in np.argsort(-s)[1:8]])
