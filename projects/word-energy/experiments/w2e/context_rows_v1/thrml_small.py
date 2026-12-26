"""mean THRML increment against the exact expected increment, one step, 6 rows, many keys"""
from core import *; import rowtrain as rt
P = Panel("dev"); lab = P.clusters(1); j = job(P, P.protos(X, lab, P.base).reshape(-1, X.shape[1]), 1); E = tabint("reads", 1.25, 1); r = 6; h = np.load(RUN / "d1_s1.npz")["K1.25|H2"].reshape(-1, 48)[:r]; N = 40
h8 = jnp.asarray(np.repeat(h, 8, 0), jnp.float32); g8 = jnp.asarray(E[j["v"][0, :r].ravel()] * LSB, jnp.float32); y = j["y"][0, :r].ravel(); ex = -8 * np.asarray(d.exact_delta(h8, g8, jnp.asarray(y / 8, jnp.float32), 1.25, False))[:, :48] * 512
with d.eng.patched(True, True): f = jax.jit(lambda k: d.sampled(k, jnp.tile(h8, (8, 1)), jnp.tile(g8, (8, 1)), jnp.tile(jnp.asarray(y), 8), 1.25, 512)[:, :48]); s = np.mean([np.asarray(f(jax.random.key(i))).reshape(8, -1, 48).mean(0) for i in range(4)], 0)
print("slope sampled v exact", float((s * ex).sum() / (ex * ex).sum()), "corr", float(np.corrcoef(s.ravel(), ex.ravel())[0, 1]), round(time.time() - t0), "s")
