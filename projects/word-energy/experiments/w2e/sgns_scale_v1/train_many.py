"""Trains several (seed, lr) of ONE arm at once: their pairs are tiled into one batch. Data order, negatives, init and lr schedule per
(seed, lr) are those of train.py. arm: w2v | wheel (exact) | blind (exact, hub count replaced by 1/6) | sampled (THRML spins only; exact formulas are never called)."""
import json, time
import jax, jax.numpy as jnp, numpy as np
import blocks as B, rw, rw_fast
K_NEG, BATCH, V, c, L = 5, 256, 1000, 4, 3
SCHED = dict(S_on=1024, S_off=512, S_free=128, warm_on=32, warm_free=64)


def train_many(fit, noise, configs, D, arm="sampled", K=.5, J=1., shuffle=False, shared=True, positives=600_000, limit=None, sched=SCHED, log=print):
    """configs: [(seed, lr), ...]. limit: stop after that many updates (probe). Returns (C, 2, V, D) and info."""
    steps = positives // BATCH; C = len(configs); W, X, P0 = {}, {}, {}
    for s in {s for s, _ in configs}:
        r = np.random.default_rng([s, 2]); pos = fit[r.integers(0, len(fit), (steps, BATCH))]; neg = r.choice(V, (steps, BATCH, K_NEG), p=noise)
        if shuffle:
            pos = pos.copy(); pos[..., 1] = fit[r.integers(0, len(fit), (steps, BATCH)), 1]
        W[s] = np.repeat(pos[..., :1], K_NEG + 1, 2).reshape(steps, -1); X[s] = np.concatenate([pos[..., 1:], neg], 2).reshape(steps, -1)
        P0[s] = np.random.default_rng([s, 1]).normal(0, .1, (2, V, D)).astype(np.float32)
    off = (np.arange(C) * V)[None, :, None]; flat = lambda A: (np.stack([A[s] for s, _ in configs], 1) + off).reshape(steps, -1).astype(np.int32)
    w, x = flat(W), flat(X); lrs = np.array([l for _, l in configs])[None] * (1 - np.arange(steps) / steps).clip(1e-3)[:, None]
    label = jnp.tile(jnp.arange(K_NEG + 1) == 0, BATCH * C).astype(jnp.float32); rw.J = J
    if arm == "w2v":
        grad = B.w2v_grad(B.OFFSET)
    else:
        rw.field_f(D // c, K); assert shared or arm == "wheel"
        grad = rw_fast.sampled_grad(K, c, L, **sched) if arm == "sampled" else rw.blind_grad(K, c) if arm == "blind" else rw.pooled_grad(K, c) if shared else rw.own_grad(K, c)

    def step(p, a):
        w_, x_, l_, k = a; dh, dg = grad(k, p[0][w_], p[1][x_], label); l_ = jnp.repeat(l_, BATCH * (K_NEG + 1))[:, None]
        return (p[0].at[w_].add(-l_ * dh), p[1].at[x_].add(-l_ * dg)), None
    chunk = jax.jit(lambda p, a: jax.lax.scan(step, p, a)[0]); keys = jax.random.split(jax.random.key(1000), steps)
    p = tuple(jnp.concatenate([jnp.asarray(P0[s][i]) for s, _ in configs]) for i in (0, 1)); end = min(limit or steps, steps); n = max(min(100, end // 2), 1); t = [time.time()]
    for a in range(0, end, n):
        s = slice(a, min(a + n, end)); p = jax.block_until_ready(chunk(p, (w[s], x[s], jnp.asarray(lrs[s], jnp.float32), keys[s]))); t.append(time.time())
        if a // n % 5 == 0:
            log(f"{arm} D={D} {s.stop}/{steps} last chunk {(t[-1] - t[-2]) / (s.stop - s.start):.4f} s/update", flush=True)
    emb = np.stack([np.asarray(q).reshape(C, V, D) for q in p], 1); rw.J = 1.
    return emb, dict(configs=[list(q) for q in configs], arm=arm, D=D, K=K, J=J, shuffle=shuffle, shared=shared, positives=end * BATCH, updates=end, seconds=t[-1] - t[0], first_chunk_s=t[1] - t[0],
                     s_per_update=(t[-1] - t[1]) / max(end - n, 1), schedule=sched if arm == "sampled" else None, device=str(jax.devices()[0]))
