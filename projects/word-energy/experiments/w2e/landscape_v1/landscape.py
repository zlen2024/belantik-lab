"""The energy landscape of ONE word: E_w(t) over the D context spins t, with word spins s, helpers and hubs summed out of the trained coupled graph (context field g = 0).
  exp(-E_w(t)) = sum_y exp(K sum y_b y_{b+1}) prod_b [e^f prod_{i in b} (1 + tanh J tanh h_i t_i)]^[y_b=+1]
The bracket is multilinear in t, so for a second word v whose spins t_i are independent with mean tanh g_i:
  log mean_{t ~ v} exp(-E_w(t)) = logZ(log R(h_w, g_v) + f, K),
which is exactly the evidence the training rule uses for the pair (w, v). Training therefore shapes this landscape."""
import sys; from pathlib import Path
H = Path(__file__).resolve().parent; sys.path[:0] = [str(H.parent / p) for p in ("sgns_vocab5k_v1", "sgns_count_v1", "sgns_scale_v1")]
import eng, rw, rw_fast as F, jax, jax.numpy as jnp, numpy as np
C = 3
def energy(h, t, K=1.25):
    """h (..., D) fields of the word, t (..., D) spins +-1 -> energy, zero = average weight under uniform t"""
    a = np.tanh(rw.J) * jnp.tanh(h) * t; x = jnp.log1p(a); M = h.shape[-1] // C; f = rw.field_f(M, K)
    return rw.logZ(jnp.full(x.shape[:-1] + (M,), f, x.dtype), K) - rw.logZ(x.reshape(*x.shape[:-1], M, C).sum(-1) + f, K)
def evidence(h, g, K=1.25):
    M = h.shape[-1] // C; f = rw.field_f(M, K); return rw.logZ(rw.log_R(h, g, C) + f, K) - rw.logZ(jnp.full(h.shape[:-1] + (M,), f), K)
def samples(key, h, K=1.25, warm=512, n=1024, on=None):
    """THRML counts of every t spin and of agreement is not available from counts; returns P(t=+1) and P(y=+1) of the word's own landscape (g = 0)."""
    D = h.shape[1]; M = D // C; _, E, w, col, _ = rw.graph(C, 2, M, K); f = rw.node_fields(C, 2, M, K, h, jnp.zeros_like(h)); want = set(range(D, 2 * D)) | set(range(5 * D, 5 * D + M))
    return F.run(key, E.tolist(), w, col.tolist(), f.T, warm, n, want, 32, "xoshiro").astype(jnp.float32) / n
