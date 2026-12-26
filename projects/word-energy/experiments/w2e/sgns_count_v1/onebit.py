"""One-bit, integer-only SGNS on the strong hub chain (rule from notes/scale2_tracks/TRACK_A.md).
For each pair the host reads every hub ONCE. If the bit equals the label the wheel is skipped; otherwise the table changes by the integer
difference of spin counts (hub clamped +1 minus hub clamped -1). No error value, no multiplication by an lr: the step shrinks because S shrinks."""
import sys, time
from pathlib import Path
H = Path(__file__).resolve().parent
for p in ("sgns_scale_v1", "sgns_chain_v1", "sgns_count_v1"): sys.path.insert(0, str(H.parent / p))
import chain as C, eng, rw, rw_fast as F, jax, jax.numpy as jnp, numpy as np
c, KN, LSB, S0 = 3, 5, 2. ** -10, 128                          # first step = S0 * LSB = lr .125

def S_of(steps): return np.clip(2 ** np.round(np.log2(np.maximum(S0 * (1 - np.arange(steps) / steps), 1))), 8, S0).astype(int)

def increments(key, h, g, label, K, S, warm):
    """Integer change of (s fields, t fields) for each pair, and the hub bits. h, g float fields; label 0/1."""
    k = jax.random.split(key, 3); D = h.shape[1]; bit = C.hub_probs(k[2], D // c, K, h, g, warm, 1)
    on, off = F.clamped_moments(k[0], h, g, True, 32, S), F.clamped_moments(k[1], h, g, False, 0, S)
    n = jnp.round((on - off) * S).astype(jnp.int32)                # counts of +1 over two replicas, on minus off
    gate = jnp.repeat((bit - label[:, None]).astype(jnp.int32), c, 1); gate = jnp.concatenate([gate, gate], 1)
    return -gate * n, bit

def train(fit, noise, configs, D, K=1., J=1., V=1000, positives=2_400_000, batch=256, warm=256, shuffle=False, limit=None, save=None, resume=None, log=print):
    """configs: list of seeds, trained side by side. resume: (emb, step) from save; draws depend only on the step, so a resumed run is identical. Pairs, negatives and init per seed are drawn as in chain.train."""
    steps = positives // batch; n = len(configs); W, X, P0 = {}, {}, {}
    for s in configs:
        r = np.random.default_rng([s, 2]); pos = fit[r.integers(0, len(fit), (steps, batch))]; neg = r.choice(V, (steps, batch, KN), p=noise).astype(np.int32)
        if shuffle: pos = pos.copy(); pos[..., 1] = fit[r.integers(0, len(fit), (steps, batch)), 1]
        W[s] = pos[..., 0].astype(np.int32); X[s] = np.concatenate([pos[..., 1:], neg], 2).reshape(steps, -1).astype(np.int32); P0[s] = np.round(np.random.default_rng([s, 1]).normal(0, .1, (2, V, D)) / LSB).astype(np.int32)
    ids = lambda A, q: np.concatenate([A[s][q] + i * V for i, s in enumerate(configs)], 1); label = jnp.tile(jnp.arange(KN + 1) == 0, batch * n).astype(jnp.float32); rw.J = J; rw.field_f(D // c, K)
    def step(S):
        def f(p, a):
            w, x, k = a; w = jnp.repeat(w, KN + 1); d, _ = increments(k, p[0][w] * LSB, p[1][x] * LSB, label, K, S, warm); return (p[0].at[w].add(d[:, :D]), p[1].at[x].add(d[:, D:])), None
        return jax.jit(lambda p, a: jax.lax.scan(f, p, a)[0])
    p = tuple(jnp.concatenate([jnp.asarray(P0[s][i]) for s in configs]) for i in (0, 1)); keys = jax.random.split(jax.random.key(3000), steps); Ss = S_of(steps); end = min(limit or steps, steps); a0 = 0
    if resume is not None: p = tuple(jnp.asarray(resume[0][:, i].reshape(n * V, D), jnp.int32) for i in (0, 1)); a0 = int(resume[1])
    t0 = time.time(); a = nx = a0; fs = {}
    emb = lambda p: np.stack([np.asarray(q).reshape(n, V, D) for q in p], 1)
    with eng.patched(True, True):
        while a < end:
            S = int(Ss[a]); b = min(a + 50, end, a + int((Ss[a:] == S).sum())); q = slice(a, b); p = jax.block_until_ready(fs.setdefault(S, step(S))(p, (ids(W, q), ids(X, q), keys[q]))); a = b
            if a >= nx: log(f"{a}/{steps} S={S} {(time.time() - t0) / (a - a0):.3f} s/update, left {(time.time() - t0) / (a - a0) * (end - a) / 60:.0f} min", flush=True); nx += max(end // 20, 50); save and save(emb(p), a)
    rw.J = 1.; e = emb(p); assert abs(e).max() < 32767, "int16 overflow"
    return e.astype(np.int16), dict(configs=list(configs), arm="onebit", D=D, V=V, K=K, J=J, shuffle=shuffle, positives=positives, updates=end, batch=batch, warm=warm, S=[int(x) for x in np.unique(Ss)], lsb=LSB, seconds=time.time() - t0, sweeps_per_pair=float(warm + 1 + 32 + 2 * Ss.mean()), device=str(jax.devices()[0]))
