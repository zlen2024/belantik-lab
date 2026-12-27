"""python split.py D reps: whole-step time against part size, back to back with rw.py."""
import sys, time; sys.path.insert(0, "../../../.tmp/tracks/E")
import jax, jax.numpy as jnp, numpy as np
import rw, rw_fast as F
D, R = int(sys.argv[1]), int(sys.argv[2]); r = np.random.default_rng(0); h, g = (jnp.asarray(r.normal(0, .6, (1536, D)), jnp.float32) for _ in range(2)); lab = jnp.tile(jnp.arange(6) == 0, 256).astype(jnp.float32)
f = {"old": jax.jit(rw.sampled_grad(.5, 4, 3))} | {f"spins={s}": jax.jit(F.sampled_grad(.5, 4, 3, spins=s)) for s in (None, 24576, 6144, 3072)}; T = {k: [] for k in f}
for k in f: jax.block_until_ready(f[k](jax.random.key(0), h, g, lab))
for i in range(R):
    for k in f: t = time.time(); jax.block_until_ready(f[k](jax.random.key(i), h, g, lab)); T[k].append(time.time() - t)
T = {k: np.array(v) for k, v in T.items()}
for k in T: q = T["old"] / T[k]; print(f"D={D} {k}: median {np.median(T[k]):.3f}s ratio median {np.median(q):.1f} range {q.min():.1f}-{q.max():.1f}", flush=True)
