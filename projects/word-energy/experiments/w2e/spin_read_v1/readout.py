"""Reading a score from spins on the SAME placed sites as training (rule from notes/scale2_tracks/TRACK_B.md).
Hubs and relays are switched off. Field h on s, g on t, +.9 on every a, -.9 on every b; couplings s-a, t-a, s-b, t-b = .9; s-c = +e, t-c = -e.
Score of a pair = (number of +1 seen on b spins) - (number seen on a spins). No formula is evaluated by the host."""
import sys, time
from pathlib import Path
H = Path(__file__).resolve().parent; sys.path[:0] = [str(H.parent / p) for p in ("sgns_vocab5k_v1", "sgns_count_v1", "sgns_scale_v1")]
import eng, rw, rw_fast as F, jax, jax.numpy as jnp, numpy as np
AL = A0 = .9; EC = .5 * float(np.arccosh(np.cosh(2 * AL + A0) * np.cosh(2 * AL - A0) / np.cosh(A0) ** 2)); S5 = H.parent / "sgns_vocab5k_v1"

def program(D):
    names, E, _, col, _ = rw.graph(3, 2, D // 3, 1.25); w = np.zeros(len(E), np.float32)
    for i, (a, b) in enumerate(E):
        k = {names[a][0], names[b][0]}
        if not k & {"y", "r"}: z = (k & set("abc")).pop(); o = (k - {z}).pop(); w[i] = AL if z in "ab" else EC if o == "s" else -EC
    k = w != 0; return E[k].tolist(), w[k], col[:5 * D].tolist()

def make(D, sweeps, warm=16, on=1.):
    E, w, col = program(D); want = {i for i in range(2 * D, 5 * D) if (i - 2 * D) % 3 < 2}; sg = jnp.array([-1 if (i - 2 * D) % 3 == 0 else 1 for i in sorted(want)], jnp.int32)
    def f(key, h, g):
        z = jnp.tile(jnp.array([A0, -A0, 0.], jnp.float32), D)[:, None] * jnp.ones((1, len(h)), jnp.float32); n = F.run(key, E, w * on, col, jnp.concatenate([h.T, g.T, z]), warm, sweeps, want, 32, "xoshiro"); return (n.astype(jnp.int32) * sg[:, None]).sum(0)
    return jax.jit(f)

def sampled(key, U, W, i, j, sweeps, B=16384, on=1., log=None):
    """integer score of pairs (U[i], W[j])"""
    n = len(i); m = -(-n // B) * B; p = np.arange(m) % n; i, j = i[p], j[p]; out = []; t = time.time(); U, W = jnp.asarray(U, jnp.float32), jnp.asarray(W, jnp.float32)
    with eng.patched(True, True):
        f = make(U.shape[1], sweeps, on=on)
        for q in range(0, m, B):
            out.append(np.asarray(f(jax.random.fold_in(key, q // B), U[i[q:q + B]], W[j[q:q + B]])))
            if log and (q // B) % log == 0: print(f"  {q + B}/{m} {time.time() - t:.0f}s", flush=True)
    return np.concatenate(out)[:n]

@jax.jit
def _ex(h, g):
    lc = lambda x: jnp.logaddexp(x, -x); w = jnp.stack([s * h + t * g + lc(AL * (s + t) + A0) + lc(AL * (s + t) - A0) + lc(EC * (s - t)) for s, t in ((1, 1), (-1, -1), (1, -1), (-1, 1))]); v = jnp.array([np.tanh(AL * k - A0) - np.tanh(AL * k + A0) for k in (2, -2, 0, 0)], jnp.float32)
    return (jax.nn.softmax(w, 0) * v[:, None, None]).sum(0).sum(-1) / 2
def exact(U, W, i, j, B=200_000):
    """expected score per sweep; check only"""
    U, W = jnp.asarray(U, jnp.float32), jnp.asarray(W, jnp.float32); return np.concatenate([np.asarray(_ex(U[i[q:q + B]], W[j[q:q + B]])) for q in range(0, len(i), B)])
def emb(s, K=1.25, tag="J1.0"): return np.load(S5 / f"runs/reads_D48_K{K}_{tag}_st-14.0_p4792320_s{s}.npz")["emb"][0].astype(np.float32) * 2. ** -14
def fields(e): u = e[0] + e[1]; u = u - u.mean(0); return u / np.linalg.norm(u, axis=1, keepdims=True) * .8 * e.shape[2] ** .5
