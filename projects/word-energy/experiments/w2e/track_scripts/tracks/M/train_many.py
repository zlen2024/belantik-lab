"""Train C = len(configs) THRML-only wheels at once: the pairs of all configs are tiled into one THRML batch of C*1536 pairs.
Data order, negatives, init and lr schedule per (seed, lr) are those of train.py; only the sampling keys differ."""
import json, time
import jax, jax.numpy as jnp, numpy as np
import rw, rw_fast
K_NEG, BATCH, V, c, L = 5, 256, 1000, 4, 3


def train_many(fit, noise, configs, D, K=.5, positives=600_000, limit=None, sched={}, log=print):
    """configs: [(seed, lr), ...]. limit: stop after that many updates (probe). Returns (C, 2, V, D) and info."""
    steps = positives // BATCH; C = len(configs); W, X, P0 = {}, {}, {}
    for s in {s for s, _ in configs}:
        r = np.random.default_rng([s, 2]); pos = fit[r.integers(0, len(fit), (steps, BATCH))]; neg = r.choice(V, (steps, BATCH, K_NEG), p=noise)
        W[s] = np.repeat(pos[..., :1], K_NEG + 1, 2).reshape(steps, -1); X[s] = np.concatenate([pos[..., 1:], neg], 2).reshape(steps, -1)
        P0[s] = np.random.default_rng([s, 1]).normal(0, .1, (2, V, D)).astype(np.float32)
    off = (np.arange(C) * V)[None, :, None]; flat = lambda A: (np.stack([A[s] for s, _ in configs], 1) + off).reshape(steps, -1).astype(np.int32)
    w, x = flat(W), flat(X); lrs = np.array([l for _, l in configs])[None] * (1 - np.arange(steps) / steps).clip(1e-3)[:, None]
    label = jnp.tile(jnp.arange(K_NEG + 1) == 0, BATCH * C).astype(jnp.float32); rw.field_f(D // c, K); grad = rw_fast.sampled_grad(K, c, L, **sched)

    def step(p, a):
        w_, x_, l_, k = a; dh, dg = grad(k, p[0][w_], p[1][x_], label); l_ = jnp.repeat(l_, BATCH * (K_NEG + 1))[:, None]
        return (p[0].at[w_].add(-l_ * dh), p[1].at[x_].add(-l_ * dg)), None
    chunk = jax.jit(lambda p, a: jax.lax.scan(step, p, a)[0]); keys = jax.random.split(jax.random.key(1000), steps)
    p = tuple(jnp.concatenate([jnp.asarray(P0[s][i]) for s, _ in configs]) for i in (0, 1)); end = min(limit or steps, steps); n = max(min(100, end // 2), 1); t = [time.time()]
    for a in range(0, end, n):
        s = slice(a, min(a + n, end)); p = jax.block_until_ready(chunk(p, (w[s], x[s], jnp.asarray(lrs[s], jnp.float32), keys[s]))); t.append(time.time())
        log(f"{s.stop}/{steps} last chunk {(t[-1] - t[-2]) / (s.stop - s.start):.4f} s/update", flush=True)
    emb = np.stack([np.asarray(q).reshape(C, V, D) for q in p], 1)
    return emb, dict(configs=configs, D=D, K=K, updates=end, seconds=t[-1] - t[0], first_chunk_s=t[1] - t[0], s_per_update=(t[-1] - t[1]) / max(end - n, 1), schedule=sched, device=str(jax.devices()[0]))
