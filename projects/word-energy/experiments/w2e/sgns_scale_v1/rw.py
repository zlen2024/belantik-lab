"""Chain-of-wheels SGNS (hubs in an open chain, the form that places periodically on Z1). u_b = log R_b + f, log R_b = sum over the wheel's dimensions of log(1 + tanh J tanh h tanh g).
P(y) ∝ exp(sum_b u_b [y_b=+1] + K sum_b y_b y_{b+1}).  Loss of a pair with label l: -log P(all y_b = l).
d loss / d theta in wheel b = (P(y_b=+1) - l) * (E_on[.] - E_off[.]).   K=0 gives disconnected wheels."""
import json
from functools import lru_cache
from pathlib import Path
import jax, jax.numpy as jnp, numpy as np
from scipy.optimize import brentq
from thrml import Block, SamplingSchedule, SpinNode, sample_states
from thrml.models import IsingEBM, IsingSamplingProgram
import graphs as G

HERE = Path(__file__).resolve().parent
J, AL, C_PLUS = 1., 1.2, .75
_lc = lambda x: np.logaddexp(x, -x) - np.log(2)
_K = lambda x: (_lc(x + 2 * AL) + _lc(x - 2 * AL) - 2 * _lc(x)) / 2
_C = lambda x: (_lc(x + 2 * AL) + _lc(x - 2 * AL) + 2 * _lc(x)) / 2
_cm = brentq(lambda x: _K(x) - (_K(C_PLUS) - J), C_PLUS, 60, xtol=1e-14)
Q = dict(al=AL, ay=(C_PLUS - _cm) / 2, a0=(C_PLUS + _cm) / 2, e=.5 * float(np.arccosh(np.exp(2 * (_K(C_PLUS) - J)))), yb=-(_C(C_PLUS) - _C(_cm)) / 2)


def logZ(u, K):
    """u: (..., M). Open chain of hubs: sum over y of exp(sum u_b [y_b=+1] + K sum_b y_b y_{b+1}). Rescaled each step."""
    W = jnp.exp(K * (jnp.array([[1., -1.], [-1., 1.]]) - 1))
    w0 = lambda x: jax.nn.softmax(jnp.stack([jnp.zeros_like(x), x], -1), -1)
    v = w0(u[..., 0]); ls = jax.nn.softplus(u[..., 0])
    for b in range(1, u.shape[-1]):
        v = (v @ W) * w0(u[..., b]); m = v.sum(-1); v = v / m[..., None]; ls = ls + jnp.log(m) + jax.nn.softplus(u[..., b])
    return ls


def marginals(u, K):
    return jax.grad(lambda u: logZ(u, K).sum())(u)


@lru_cache(None)
def field_f(M, K):
    """Field making the mean P(y_b=+1) = 1/6 (one positive per five negatives) when no wheel has evidence.
    NumPy on purpose: it is also called while JAX is tracing."""
    W = np.exp(K * (np.array([[1., -1.], [-1., 1.]]) - 1))

    def mean_p(f):
        w = np.array([1., np.exp(f)]); fw = [w / w.sum()]; bw = [np.ones(2)]
        for _ in range(M - 1):
            v = (fw[-1] @ W) * w; fw.append(v / v.sum())
            v = W @ (w * bw[-1]); bw.append(v / v.sum())
        p = np.array(fw) * np.array(bw[::-1])
        return float((p[:, 1] / p.sum(1)).mean())
    return brentq(lambda f: mean_p(f) - 1 / 6, -8, 3, xtol=1e-10)


def log_R(h, g, c):
    x = jnp.log1p(np.tanh(J) * jnp.tanh(h) * jnp.tanh(g))
    return x.reshape(*x.shape[:-1], x.shape[-1] // c, c).sum(-1)


def readout(h, g, K, c):
    """Chip-native score: mean over wheels of P(y_b=+1), which a chip estimates by counting hub spins."""
    return marginals(log_R(h, g, c) + field_f(h.shape[-1] // c, K), K).mean(-1)


def exact_grad(K, c):
    def f(key, h, g, label):
        fld = field_f(h.shape[1] // c, K)
        def loss(h, g):
            u = log_R(h, g, c) + fld
            return (logZ(u, K) - label * u.sum(-1)).sum()
        return jax.grad(loss, (0, 1))(h, g)
    return f


def pooled_grad(K, c):
    """Shared-error rule: every wheel uses r = mean over wheels of P(y_b=+1) - label, times its own (E_on - E_off).
    This is a local learning rule, not the exact gradient of one loss."""
    def f(key, h, g, label):
        M = h.shape[1] // c
        u, vjp = jax.vjp(lambda h, g: log_R(h, g, c), h, g)
        r = marginals(u + field_f(M, K), K).mean(-1) - label
        return vjp(jnp.repeat(r[:, None], M, 1).astype(u.dtype))
    return f


def blind_grad(K, c):
    """Control: the hub count is never read; its base rate 1/6 replaces it. Needs no free phase, switch or chain."""
    def f(key, h, g, label):
        return jax.vjp(lambda h, g: log_R(h, g, c), h, g)[1](jnp.repeat((1 / 6 - label)[:, None], h.shape[1] // c, 1).astype(h.dtype))
    return f


def own_grad(K, c):
    """Ablation: each wheel uses its own error P(y_b=+1) - label (no sharing through the hub count)."""
    def f(key, h, g, label):
        M = h.shape[1] // c
        u, vjp = jax.vjp(lambda h, g: log_R(h, g, c), h, g)
        return vjp((marginals(u + field_f(M, K), K) - label[:, None]).astype(u.dtype))
    return f


# ---------- the placed spin graph ----------
@lru_cache(None)
def graph(c, L, M, K):
    """Nodes, couplings and sites of one pair's chain of M wheels, from the verified periodic placement."""
    p = json.loads((HERE / f"periodic_c{c}_L{L}.json").read_text()); v = p["v"]; D = M * c
    names = [f"s{d}" for d in range(D)] + [f"t{d}" for d in range(D)] + [f"{k}{d}" for d in range(D) for k in "abc"] + [f"y{b}" for b in range(M)]
    names += [f"r{b}_{k}" for b in range(M - 1) for k in range(L - 1)]
    idx = {n: i for i, n in enumerate(names)}
    glob = lambda b, n: f"y{b}" if n == "y" else f"r{b}_{n[1:]}" if n[0] == "r" else f"{n[0]}{b * c + int(n[1:])}"
    sites = {idx[glob(b, n)]: (x + b * v[0], y + b * v[1]) for b in range(M) for n, (x, y) in p["pos"].items() if not (b == M - 1 and n[0] == "r")}
    W = {"a": {"s": Q["al"], "t": Q["al"], "y": Q["ay"]}, "b": {"s": Q["al"], "t": Q["al"], "y": -Q["ay"]}, "c": {"s": Q["e"], "t": -Q["e"]}}
    k_link = float(np.arctanh(np.tanh(K) ** (1 / L))) if K else 0.
    E, w = [], []
    for b in range(M):
        for i in range(c):
            for u, z in G.gadget_edges(i, "y"):
                E.append((idx[glob(b, u)], idx[glob(b, z)])); w.append(W[u[0]][z[0]])
        if b < M - 1:
            chain = [f"y{b}"] + [f"r{b}_{k}" for k in range(L - 1)] + [f"y{b + 1}"]
            for u, z in zip(chain, chain[1:]):
                E.append((idx[u], idx[z])); w.append(k_link)
    colour = np.array([sum(sites[i]) % 2 for i in range(len(names))])
    return names, np.array(E), np.array(w, np.float32), colour, sites


def node_fields(c, L, M, K, h, g):
    """h, g: (N, D) -> (N, spins)."""
    names, *_ = graph(c, L, M, K); N = h.shape[0]; D = M * c
    aux = jnp.tile(jnp.array([Q["a0"], -Q["a0"], 0.], h.dtype), (N, D))
    y = jnp.full((N, M), field_f(M, K) / 2 + c * (-.5 * np.log(np.cosh(J)) + Q["yb"]), h.dtype)
    return jnp.concatenate([h, g, aux, y, jnp.zeros((N, len(names) - 5 * D - M), h.dtype)], 1)


@lru_cache(None)
def tiled(c, L, M, K, N, clamp):
    names, E, w, colour, _ = graph(c, L, M, K); n = len(names)
    nodes = [SpinNode() for _ in range(N * n)]
    edges = [(nodes[i * n + u], nodes[i * n + z]) for i in range(N) for u, z in E]
    hubs = set(range(5 * M * c, 5 * M * c + M))
    ids = [[i * n + j for i in range(N) for j in range(n) if colour[j] == p and not (clamp and j in hubs)] for p in (0, 1)]
    cl = [i * n + j for i in range(N) for j in sorted(hubs)] if clamp else []
    return nodes, edges, np.tile(w, N), ids, cl


def draw(key, c, L, M, K, h, g, y, warmup, samples):
    """One chain per pair. y = None: free; y = +1/-1: all hubs clamped. Returns (samples, N, spins) bool."""
    N = h.shape[0]; n = len(graph(c, L, M, K)[0])
    nodes, edges, w, ids, cl = tiled(c, L, M, K, N, y is not None)
    f = node_fields(c, L, M, K, h, g).ravel()
    model = IsingEBM(nodes, edges, f, jnp.asarray(w, f.dtype), jnp.array(1., f.dtype))
    free = [Block([nodes[i] for i in b]) for b in ids]
    prog = IsingSamplingProgram(model, free, [Block([nodes[i] for i in cl])] if cl else [])
    ks = jax.random.split(key, 3)
    init = [jax.random.bernoulli(k, jax.nn.sigmoid(2 * f[np.array(b)])) for k, b in zip(ks, ids)]
    clamp = [jnp.full(len(cl), y > 0)] if cl else []
    out = sample_states(ks[2], prog, SamplingSchedule(warmup, samples, 1), init, clamp, [Block(nodes)])[0]
    return out.reshape(samples, N, n)


@lru_cache(None)
def clamped_nodes(n):
    """Hub clamped: the switch is not needed, so each dimension is reprogrammed on the SAME placed sites as s - a - t
    (b, c idle). One field-free mediator a with coupling A1 gives exactly J between s and t; for y=-1 it is set to 0."""
    s, t, a = ([SpinNode() for _ in range(n)] for _ in range(3))
    return s, t, a, list(zip(s + t, a + a))


def clamped_moments(key, h, g, on, warmup, samples):
    """THRML estimate of E[s], E[t] with every hub clamped to +1 (on) or -1. Returns (N, 2D)."""
    N, D = h.shape; n = N * D; s, t, a, edges = clamped_nodes(n); A1 = np.arctanh(np.sqrt(np.tanh(J))) if on else 0.
    f = jnp.concatenate([h.ravel(), g.ravel(), jnp.zeros(n, h.dtype)])
    model = IsingEBM(s + t + a, edges, f, jnp.full(2 * n, A1, h.dtype), jnp.array(1., h.dtype))
    prog = IsingSamplingProgram(model, [Block(a), Block(s + t)], []); k = jax.random.split(key, 3)
    init = [jax.random.bernoulli(k[0], .5, (n,)), jax.random.bernoulli(k[1], jax.nn.sigmoid(2 * f[:2 * n]))]
    x = sample_states(k[2], prog, SamplingSchedule(warmup, samples, 1), init, [], [Block(s + t)])[0]
    m = 2 * x.mean(0, dtype=h.dtype) - 1
    return jnp.concatenate([m[:n].reshape(N, D), m[n:].reshape(N, D)], 1)


def sampled_grad(K, c, L, S_on=1024, S_off=512, S_free=128, warm_on=32, warm_free=64):
    """Shared-error gradient from THRML spins only: free chain (hub count), hubs clamped +1, hubs clamped -1."""
    def f(key, h, g, label):
        N, D = h.shape; M = D // c; k = jax.random.split(key, 3)
        d = clamped_moments(k[0], h, g, True, warm_on, S_on) - clamped_moments(k[1], h, g, False, 1, S_off)
        P = draw(k[2], c, L, M, K, h, g, None, warm_free, S_free)[:, :, 5 * D:5 * D + M].mean((0, 2), dtype=h.dtype)
        d = (P - label)[:, None] * d
        return d[:, :D], d[:, D:]
    return f
