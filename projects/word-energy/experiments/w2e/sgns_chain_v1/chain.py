"""Chain-only SGNS: every wheel uses its OWN hub error P(y_b=+1) - label; the host never averages hubs, so wheels can only share evidence
through the hub chain. W3 wheels (c=3), one relay per link (L=2), K=1. Exact version: rw.own_grad (gradient of -log P(all y_b = label))."""
import sys, time
from pathlib import Path
for p in (Path(__file__).resolve().parent, Path(__file__).resolve().parents[1] / "sgns_scale_v1"): sys.path.insert(0, str(p))
import jax, jax.numpy as jnp, numpy as np
import blocks as B, rw, rw_fast as F
c, L, V, K_NEG, BATCH = 3, 2, 1000, 5, 256
SCHED = dict(S_on=1024, S_off=512, S_free=512, warm_on=32, warm_free=256)


def hub_probs(key, M, K, h, g, warmup, samples):
    """THRML estimate of P(y_b=+1) for every hub. (N, M)."""
    _, E, w, colour, _ = rw.graph(c, L, M, K); D = M * c; f = rw.node_fields(c, L, M, K, h, g)
    if rw.J == 0:
        w = np.where((E >= 5 * D).all(1), w, 0).astype(np.float32); f = f.at[:, 5 * D:5 * D + M].set(rw.field_f(M, K) / 2)
    return F.run(key, E.tolist(), w, colour.tolist(), f.T, warmup, samples, set(range(5 * D, 5 * D + M)), 32, "xoshiro").T.astype(h.dtype) / samples


def sampled_own(K, S_on, S_off, S_free, warm_on, warm_free):
    def f(key, h, g, label):
        D = h.shape[1]; k = jax.random.split(key, 3)
        d = F.clamped_moments(k[0], h, g, True, warm_on, S_on) - F.clamped_moments(k[1], h, g, False, 32, S_off)
        r = jnp.repeat(hub_probs(k[2], D // c, K, h, g, warm_free, S_free) - label[:, None], c, 1)
        return r * d[:, :D], r * d[:, D:]
    return f


def train(fit, noise, configs, D, arm, K=1., J=1., shuffle=False, positives=600_000, limit=None, sched=SCHED, log=print):
    """arm: w2v | own (exact) | sampled. Data, negatives, init and lr schedule per (seed, lr) as in sgns_scale_v1/train.py."""
    steps = positives // BATCH; C = len(configs); W, X, P0 = {}, {}, {}
    for s in {s for s, _ in configs}:
        r = np.random.default_rng([s, 2]); pos = fit[r.integers(0, len(fit), (steps, BATCH))]; neg = r.choice(V, (steps, BATCH, K_NEG), p=noise)
        if shuffle: pos = pos.copy(); pos[..., 1] = fit[r.integers(0, len(fit), (steps, BATCH)), 1]
        W[s] = np.repeat(pos[..., :1], K_NEG + 1, 2).reshape(steps, -1); X[s] = np.concatenate([pos[..., 1:], neg], 2).reshape(steps, -1); P0[s] = np.random.default_rng([s, 1]).normal(0, .1, (2, V, D)).astype(np.float32)
    off = (np.arange(C) * V)[None, :, None]; flat = lambda A: (np.stack([A[s] for s, _ in configs], 1) + off).reshape(steps, -1).astype(np.int32)
    w, x = flat(W), flat(X); lrs = np.array([l for _, l in configs])[None] * (1 - np.arange(steps) / steps).clip(1e-3)[:, None]; label = jnp.tile(jnp.arange(K_NEG + 1) == 0, BATCH * C).astype(jnp.float32); rw.J = J
    if arm != "w2v": rw.field_f(D // c, K)
    grad = B.w2v_grad(B.OFFSET) if arm == "w2v" else rw.own_grad(K, c) if arm == "own" else sampled_own(K, **sched)

    def step(p, a):
        w_, x_, l_, k = a; dh, dg = grad(k, p[0][w_], p[1][x_], label); l_ = jnp.repeat(l_, BATCH * (K_NEG + 1))[:, None]
        return (p[0].at[w_].add(-l_ * dh), p[1].at[x_].add(-l_ * dg)), None
    chunk = jax.jit(lambda p, a: jax.lax.scan(step, p, a)[0]); keys = jax.random.split(jax.random.key(2000), steps); p = tuple(jnp.concatenate([jnp.asarray(P0[s][i]) for s, _ in configs]) for i in (0, 1)); end = min(limit or steps, steps); n = max(min(100, end // 2), 1); t = [time.time()]
    for a in range(0, end, n):
        s = slice(a, min(a + n, end)); p = jax.block_until_ready(chunk(p, (w[s], x[s], jnp.asarray(lrs[s], jnp.float32), keys[s]))); t.append(time.time())
        if a // n % 5 == 0: log(f"{arm} D={D} {s.stop}/{steps} last chunk {(t[-1] - t[-2]) / (s.stop - s.start):.4f} s/update", flush=True)
    rw.J = 1.
    return np.stack([np.asarray(q).reshape(C, V, D) for q in p], 1), dict(configs=[list(q) for q in configs], arm=arm, D=D, c=c, L=L, K=K, J=J, shuffle=shuffle, updates=end, seconds=t[-1] - t[0], s_per_update=(t[-1] - t[1]) / max(end - n, 1), schedule=sched if arm == "sampled" else None, device=str(jax.devices()[0]))
