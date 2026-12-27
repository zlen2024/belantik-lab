"""train_many against train.py with the exact rule (must agree), the split estimator, and the free phase with more repeats."""
import sys; sys.path.insert(0, "../../../.tmp/tracks/E")
import jax, jax.numpy as jnp, numpy as np
import rw, rw_fast as F, train, train_many as TM
z = np.load("runs/data.npz"); a = (z["fit_pairs"], z["noise"]); fast = F.sampled_grad; quiet = lambda *x, **k: None
F.sampled_grad = lambda K, c, L, **k: rw.pooled_grad(K, c); e, _ = TM.train_many(*a, [(0, .28), (1, .4)], 8, positives=25600, log=quiet)
print("exact rule, tiled vs train.py, max diff", [float(abs(e[i] - train.train("wheel", 8, lr, s, positives=25600)[0]).max()) for i, (s, lr) in enumerate([(0, .28), (1, .4)])], flush=True); F.sampled_grad = fast
r = np.random.default_rng(0); lab = jnp.tile(jnp.arange(6) == 0, 256).astype(jnp.float32)
for D, n, m in ((8, 60, 15), (32, 40, 8)):
    h, g = (jnp.asarray(r.normal(0, .6, (1536, D)), jnp.float32) for _ in range(2)); M = D // 4; ex = np.asarray(rw.readout(h, g, .5, 4), float); c = ex - ex.mean()
    for nm, fn, k_ in (("new", lambda k: F.free_hub_mean(k, 4, 3, M, .5, h, g, 64, 128), n), ("old", lambda k: rw.draw(k, 4, 3, M, .5, h, g, None, 64, 128)[:, :, 5 * D:5 * D + M].mean((0, 2), dtype=jnp.float32), m)):
        fn = jax.jit(fn); x = np.stack([np.asarray(fn(jax.random.key(900 + i)), float) for i in range(k_)]); s = (x * c).sum(1) / (c * c).sum()
        print(f"free D={D} {nm} reps {k_}: slope {s.mean():.3f} +- {s.std(ddof=1) / k_ ** .5:.3f}, bias {(x - ex).mean():+.5f} +- {(x - ex).mean(1).std(ddof=1) / k_ ** .5:.5f}, noise {((x - ex) ** 2).mean() ** .5:.4f}", flush=True)
    e = np.asarray(jnp.concatenate(rw.pooled_grad(.5, 4)(None, h, g, lab), 1), float); fn = jax.jit(F.sampled_grad(.5, 4, 3, spins=6144)); x = np.stack([np.asarray(jnp.concatenate(fn(jax.random.key(i), h, g, lab), 1), float) for i in range(8)])
    s = (x * e).sum((1, 2)) / (e * e).sum(); print(f"split grad D={D}: slope {s.mean():.4f} +- {s.std(ddof=1) / 8 ** .5:.4f}, noise/signal {(((x - e) ** 2).mean() / (e ** 2).mean()) ** .5:.4f}", flush=True)
