"""Speed inside the training loop (scan of 10 updates, as in train.py), old and new alternating; then the default split against the exact gradient."""
import sys, time; sys.path.insert(0, "../../../.tmp/tracks/E")
import jax, jax.numpy as jnp, numpy as np
import rw, rw_fast as F
D, R = int(sys.argv[1]), int(sys.argv[2]); r = np.random.default_rng(0); lab = jnp.tile(jnp.arange(6) == 0, 256).astype(jnp.float32); w, x = (jnp.asarray(r.integers(0, 1000, (10, 1536)), jnp.int32) for _ in range(2)); rw.field_f(D // 4, .5)
p = tuple(jnp.asarray(r.normal(0, .6, (1000, D)), jnp.float32) for _ in range(2)); ch = {}
for nm, gr in (("old", rw.sampled_grad(.5, 4, 3)), ("new", F.sampled_grad(.5, 4, 3))):
    def step(p, a, gr=gr):
        dh, dg = gr(a[2], p[0][a[0]], p[1][a[1]], lab); return (p[0].at[a[0]].add(-.01 * dh), p[1].at[a[1]].add(-.01 * dg)), None
    ch[nm] = jax.jit(lambda p, k, step=step: jax.lax.scan(step, p, (w, x, k))[0]); jax.block_until_ready(ch[nm](p, jax.random.split(jax.random.key(0), 10)))
T = {k: [] for k in ch}
for i in range(R):
    for k in ch: t = time.time(); jax.block_until_ready(ch[k](p, jax.random.split(jax.random.key(i), 10))); T[k].append((time.time() - t) / 10)
q = np.array(T["old"]) / np.array(T["new"]); print(f"loop D={D}: old {np.median(T['old']):.3f} new {np.median(T['new']):.3f} s/update, ratio median {np.median(q):.1f} range {q.min():.1f}-{q.max():.1f}", flush=True)
for D in (8, 32):
    h, g = (jnp.asarray(r.normal(0, .6, (1536, D)), jnp.float32) for _ in range(2)); e = np.asarray(jnp.concatenate(rw.pooled_grad(.5, 4)(None, h, g, lab), 1), float); fn = jax.jit(F.sampled_grad(.5, 4, 3)); m = np.stack([np.asarray(jnp.concatenate(fn(jax.random.key(i), h, g, lab), 1), float) for i in range(16)])
    s = (m * e).sum((1, 2)) / (e * e).sum(); print(f"default split D={D}: slope {s.mean():.4f} +- {s.std(ddof=1) / 4:.4f}, noise/signal {(((m - e) ** 2).mean() / (e ** 2).mean()) ** .5:.4f}", flush=True)
