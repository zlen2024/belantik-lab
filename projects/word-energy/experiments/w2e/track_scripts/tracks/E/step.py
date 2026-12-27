"""Whole gradient step, old and new back to back. python step.py D reps; then a short train_many smoke test (D=8 only)."""
import sys, time; sys.path.insert(0, "../../../.tmp/tracks/E")
import jax, jax.numpy as jnp, numpy as np
import rw, rw_fast as F
D, R = int(sys.argv[1]), int(sys.argv[2]); r = np.random.default_rng(0); h, g = (jnp.asarray(r.normal(0, .6, (1536, D)), jnp.float32) for _ in range(2)); lab = jnp.tile(jnp.arange(6) == 0, 256).astype(jnp.float32)
f = {"old": jax.jit(rw.sampled_grad(.5, 4, 3)), "new": jax.jit(F.sampled_grad(.5, 4, 3))}; T = {k: [] for k in f}
for k in f: jax.block_until_ready(f[k](jax.random.key(0), h, g, lab))
for i in range(R):
    for k in f: t = time.time(); jax.block_until_ready(f[k](jax.random.key(i), h, g, lab)); T[k].append(time.time() - t)
q = np.array(T["old"]) / np.array(T["new"]); print(f"D={D} old {np.median(T['old']):.3f}s new {np.median(T['new']):.3f}s ratio median {np.median(q):.1f} range {q.min():.1f}-{q.max():.1f}", flush=True)
if D == 8:
    from train_many import train_many
    z = np.load("runs/data.npz"); a = (z["fit_pairs"], z["noise"], [(0, .28), (1, .4)], 8); e, info = train_many(*a, limit=40); print(e.shape, info)
    one, _ = train_many(*a[:2], [(1, .4)], 8, limit=40); ex = None
    print("moved rms", [(e[j] - np.random.default_rng([s, 1]).normal(0, .1, (2, 1000, 8))).std().round(4) for j, s in ((0, 0), (1, 1))], "config 1 alone vs tiled: update correlation", np.corrcoef((e[1] - (i := np.random.default_rng([1, 1]).normal(0, .1, (2, 1000, 8)))).ravel(), (one[0] - i).ravel())[0, 1].round(3))
    import train; g0 = rw.sampled_grad; rw.sampled_grad = F.sampled_grad; p, inf = train.train("wheel", 8, .4, 1, positives=600_000 // 256 * 0 + 5120, sampled=True); print("train.py with patch runs:", p.shape, np.isfinite(p).all(), round(inf["seconds"], 1), "s for", inf["updates"])
