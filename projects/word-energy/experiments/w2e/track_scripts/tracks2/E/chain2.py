"""Cheaper schedule for the strong-chain SGNS (chain.py): short clamped phases + PERSISTENT free chains (one per batch slot, never reset).
Slots keep their label (row % 6 == 0 is the positive), so a chain always restarts from a pair with the same label. Same graph, K, J, own-error rule.
Light engine (eng.py): xoroshiro64**, one 32-bit draw for two chains, uint16 counters. Host work: as chain.py; the chains need nothing extra."""
import sys, time
import chain as C, eng, rw, rw_fast as F, jax, jax.numpy as jnp, numpy as np
from thrml import SamplingSchedule
from thrml.block_sampling import sample_with_observation
from thrml.observers import AbstractObserver
import equinox as eqx
c, L, V, KN, BATCH = 3, 2, 1000, 5, 256
SCHED = dict(S_on=128, S_off=64, S_free=128, warm_on=32, warm_off=0, warm_free=64)          # off phase: spins are independent, exact after one update

class HubCountLast(AbstractObserver):
    hub: tuple = eqx.field(static=True); shapes: tuple = eqx.field(static=True)
    def init(self): return [jnp.zeros(self.shapes[i], jnp.uint16) for i in self.hub], [jnp.zeros(s, bool) for s in self.shapes]
    def __call__(self, prog, sf, sc, carry, it): return ([a + sf[i].astype(jnp.uint16) for a, i in zip(carry[0], self.hub)], list(sf)), None

def free_phase(key, M, K, h, g, warm, S, state=None):
    """state (spins, N) bool or None (cold start). Returns P(y_b=+1) estimates (N, M) and the last state."""
    _, E, w, col, _ = rw.graph(c, L, M, K); D = M * c; f = rw.node_fields(c, L, M, K, h, g).T; n, N = f.shape; hubs = set(range(5 * D, 5 * D + M))
    if rw.J == 0: w = np.where((E >= 5 * D).all(1), w, 0).astype(np.float32); f = f.at[5 * D:5 * D + M].set(rw.field_f(M, K) / 2)
    prog, bl = F.build(jax.random.fold_in(key, 1), E.tolist(), w, col.tolist(), f, hubs, 32, "xoshiro"); ks = jax.random.split(key, len(bl) + 1)
    st = [jax.random.bernoulli(k, jax.nn.sigmoid(2 * f[np.array(b)])) if state is None else state[np.array(b)] for k, b in zip(ks, bl)]
    hub = tuple(j for j, b in enumerate(bl) if b[0] in hubs); obs = HubCountLast(hub, tuple((len(b), N) for b in bl))
    (cnt, last), _ = sample_with_observation(ks[-1], prog, SamplingSchedule(warm, S, 1), st, [], obs.init(), obs)
    return jnp.concatenate(cnt)[np.argsort(np.concatenate([bl[j] for j in hub]))].T.astype(h.dtype) / S, jnp.concatenate(last)[np.argsort(np.concatenate(bl))]

def sampled(K, S_on, S_off, S_free, warm_on, warm_off, warm_free):
    def f(key, h, g, label, state):
        D = h.shape[1]; k = jax.random.split(key, 3)
        d = F.clamped_moments(k[0], h, g, True, warm_on, S_on) - F.clamped_moments(k[1], h, g, False, warm_off, S_off)
        P, state = free_phase(k[2], D // c, K, h, g, warm_free, S_free, state); r = jnp.repeat(P - label[:, None], c, 1); return r * d[:, :D], r * d[:, D:], state
    return f

def train(fit, noise, configs, D, K=1., J=1., positives=600_000, limit=None, sched=SCHED, shuffle=False, save=None, light=True, log=print):
    """Same data, init and lr rule as chain.train for the same (seed, lr). save(emb, step): called after every tenth of the run."""
    steps = positives // BATCH; n = len(configs); ns = 5 * D + 2 * (D // c) - 1; W, X, P0 = {}, {}, {}
    for s in {s for s, _ in configs}:
        r = np.random.default_rng([s, 2]); pos = fit[r.integers(0, len(fit), (steps, BATCH))]; neg = r.choice(V, (steps, BATCH, KN), p=noise).astype(np.int32)
        if shuffle: pos = pos.copy(); pos[..., 1] = fit[r.integers(0, len(fit), (steps, BATCH)), 1]
        W[s] = pos[..., 0].astype(np.int32); X[s] = np.concatenate([pos[..., 1:], neg], 2).reshape(steps, -1).astype(np.int32); P0[s] = np.random.default_rng([s, 1]).normal(0, .1, (2, V, D)).astype(np.float32)
    ids = lambda A, s: np.concatenate([A[q][s] + i * V for i, (q, _) in enumerate(configs)], 1); lrs = np.array([l for _, l in configs])[None] * (1 - np.arange(steps) / steps).clip(1e-3)[:, None]
    lab = jnp.tile(jnp.arange(KN + 1) == 0, BATCH * n).astype(jnp.float32); rw.J = J; rw.field_f(D // c, K); G = sampled(K, **sched)
    def step(cr, a):
        p, st = cr; w_, x_, l_, k = a; w_ = jnp.repeat(w_, KN + 1); dh, dg, st = G(k, p[0][w_], p[1][x_], lab, st); l_ = jnp.repeat(l_, BATCH * (KN + 1))[:, None]
        return ((p[0].at[w_].add(-l_ * dh), p[1].at[x_].add(-l_ * dg)), st), None
    p = tuple(jnp.concatenate([jnp.asarray(P0[s][i]) for s, _ in configs]) for i in (0, 1)); keys = jax.random.split(jax.random.key(2000), steps); end = min(limit or steps, steps); m = max(min(100, end // 2), 1); t = [time.time()]; emb = lambda p: np.stack([np.asarray(q).reshape(n, V, D) for q in p], 1)
    with eng.patched(light, light):
        chunk = jax.jit(lambda cr, a: jax.lax.scan(step, cr, a)[0]); s0 = slice(0, 1); w0, x0 = np.repeat(ids(W, s0)[0], KN + 1), ids(X, s0)[0]
        st = jax.jit(lambda k, h, g: free_phase(k, D // c, K, h, g, 512, 1)[1])(jax.random.key(1999), p[0][w0], p[1][x0]); cr = (p, st)          # one long warm-up, once per run
        for a in range(0, end, m):
            s = slice(a, min(a + m, end)); cr = jax.block_until_ready(chunk(cr, (ids(W, s), ids(X, s), jnp.asarray(lrs[s], jnp.float32), keys[s]))); t.append(time.time()); q = a // m
            if save and (q + 1) % max(end // m // 10, 1) == 0: save(emb(cr[0]), s.stop)
            if q % 5 == 0: log(f"D={D} {s.stop}/{steps} {(t[-1] - t[-2]) / (s.stop - s.start):.4f} s/update", flush=True)
    rw.J = 1.; return emb(cr[0]), dict(configs=[list(q) for q in configs], arm="sampled_persistent", D=D, K=K, J=J, shuffle=shuffle, positives=positives, updates=end, seconds=t[-1] - t[0], s_per_update=(t[-1] - t[1]) / max(end - m, 1), schedule=sched, light=light, device=str(jax.devices()[0]))
