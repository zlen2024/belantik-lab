import itertools; from landscape import *; jax.config.update("jax_enable_x64", True)
r = np.random.default_rng(0); T = np.array(list(itertools.product((-1., 1.), repeat=9))); mx = 0
for K in (0., 1., 1.25):
    h, g = jnp.asarray(r.normal(0, .8, (2, 20, 9))); E = energy(h[:, None], T[None], K); lp = jnp.log(jnp.prod((1 + T[None] * jnp.tanh(g)[:, None]) / 2, -1)); mx = max(mx, float(abs(jax.scipy.special.logsumexp(lp - E, 1) - evidence(h, g, K)).max()))
print("identity log<exp(-E_w)>_v = evidence, max error", mx)
S = Path(H.parent / "sgns_vocab5k_v1/runs"); e = np.load(S / "reads_D48_K1.25_J1.0_st-14.0_p4792320_s0.npz")["emb"][0].astype(np.float64) * 2. ** -14; w = np.load(S / "data/vocab.npz")["words"][:5000].tolist(); ix = {x: i for i, x in enumerate(w)}
# how much of each landscape is NOT a sum of single-spin terms (needs coupling)
q = r.integers(100, 5000, 300); T = r.choice([-1., 1.], (4000, 48)); 
for K in (1.25, 0.):
    E = np.asarray(energy(jnp.asarray(e[0][q])[:, None], jnp.asarray(T)[None], K)); Z = np.c_[np.ones(len(T)), T]; b = np.linalg.lstsq(Z, E.T, rcond=None)[0]; adj = ((E.T - Z @ b) ** 2).sum(0) / (len(T) - 49) / E.T.var(0); print("K", K, "energy sd", E.std(1).mean().round(3), "share of energy variance not explained by single-spin fields: median", np.median(adj).round(3), "90%", np.quantile(adj, .9).round(3))
# exact vs THRML of the word's own landscape
jax.config.update("jax_enable_x64", False); q = q[:256]; h = jnp.asarray(e[0][q], jnp.float32); M = 16; K = 1.25; f = rw.field_f(M, K); P = np.asarray(rw.marginals(jnp.full((256, M), f) , K)); m = np.tanh(rw.J) * np.tanh(np.asarray(h)) * np.repeat(P, 3, 1)
with eng.patched(True, True): x = np.asarray(jax.jit(lambda k, h: samples(k, h, n=8192))(jax.random.key(1), h))
x = x if x.shape[0] == 256 else x.T; print(x.shape); t = 2 * x[:, :48] - 1; print("THRML mean t vs exact: slope", np.polyfit(m.ravel(), t.ravel(), 1)[0].round(3), "corr", np.corrcoef(m.ravel(), t.ravel())[0, 1].round(3), "hub mean", x[:, 48:].mean().round(4), P.mean().round(4))
