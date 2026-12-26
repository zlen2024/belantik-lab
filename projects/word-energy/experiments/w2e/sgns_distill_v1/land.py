"""Does the ENERGY LANDSCAPE itself carry meaning? Readouts of one trained table E (V, D), all exact here:
 vector    cosine of centred fields
 overlap   kernel cosine of landscapes: ev(w,v) - (ev(w,w) + ev(v,v))/2, ev = log mean_{t~v} exp(-E_w(t)) (the quantity trained)
 shape     correlation of the two energy functions E_w(t), E_v(t) over 4,096 fixed random spin patterns t
 share     part of the variance of E_w(t) that no sum of single-spin terms explains (0 = 'just a vector')"""
import sys; from pathlib import Path; H = Path(__file__).resolve().parent; sys.path[:0] = [str(H), str(H.parent / "landscape_v1")]
from landscape import *; import refs; H = Path(__file__).resolve().parent
EV = jax.jit(evidence, static_argnums=2)
def ev(E, a, b, K): return np.concatenate([np.asarray(EV(jnp.asarray(E[a[o:o + 100000]]), jnp.asarray(E[b[o:o + 100000]]), K)) for o in range(0, len(a), 100000)])
def score(Q, f):
    a, b = [], []
    for q in Q: n = np.array(q["neg"]).ravel(); b += [*q["gold"], *n]; a += [q["q"]] * (len(q["gold"]) + len(n))
    s = f(np.array(a), np.array(b)); o, k = [], 0
    for q in Q: g = len(q["gold"]); p = s[k:k + g, None]; n = s[k + g:k + g + 100 * g].reshape(g, 100); k += 101 * g; o.append(np.mean((p > n) + .5 * (p == n)) - .5)
    return np.array(o)
def shape_table(E, K, n=4096):
    T = jnp.asarray(np.random.default_rng(7).choice([-1., 1.], (n, E.shape[1])), jnp.float32); f = jax.jit(lambda h: energy(h[:, None], T[None], K)); return np.concatenate([np.asarray(f(jnp.asarray(E[o:o + 100]))) for o in range(0, len(E), 100)]), np.asarray(T)
def share(U, T, rows): Z = np.c_[np.ones(len(T)), T]; Y = U[rows].T; b = np.linalg.lstsq(Z, Y, rcond=None)[0]; return ((Y - Z @ b) ** 2).sum(0) / (len(T) - Z.shape[1]) / Y.var(0)
def readouts(E, Q, K):
    E = E.astype(np.float32); i = np.arange(len(E)); d = ev(E, i, i, K); un = refs.un; r = dict(vector=refs.gain(E, Q)); r["overlap"] = score(Q, lambda a, b: ev(E, a, b, K) - (d[a] + d[b]) / 2)
    U, T = shape_table(E, K); r["shape"] = refs.gain(U - U.mean(1, keepdims=True), Q); r["share"] = share(U, T, np.random.default_rng(5).integers(0, len(E), 300)); return r
if __name__ == "__main__":
    Q = refs.load(5000, "dev")
    for a in sys.argv[1:]:
        n, K = a.split(":"); r = readouts(np.load(H / f"runs/{n}.npy"), Q, float(K)); print(a, {k: round(float(np.median(v) if k == "share" else v.mean()), 4) for k, v in r.items()}, flush=True)
