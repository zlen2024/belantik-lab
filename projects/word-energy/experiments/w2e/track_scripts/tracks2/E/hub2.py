"""Different starts / dynamics of the free phase. THRML. modes: cold persist slot anneal K0 L1"""
import sys, time; sys.path[:0] = [".", "../../../.tmp/tracks2/E"]
from hub import *

def graph_L1(M, K):
    """hubs coupled directly (no relay); wheel b has the opposite colouring to wheel b-1. Two-colourable; NO Z1 placement checked."""
    _, E, w, colour, _ = rw.graph(3, 2, M, K); D = 3 * M; keep = E.max(1) < 5 * D + M; E, w = E[keep], w[keep]
    E = np.r_[E, [[5 * D + b, 5 * D + b + 1] for b in range(M - 1)]]; w = np.r_[w, np.full(M - 1, K, np.float32)].astype(np.float32); n = 5 * D + M; col = np.full(n, -1); adj = [[] for _ in range(n)]
    for u, v in E: adj[u].append(v); adj[v].append(u)
    col[5 * D] = 0; q = [5 * D]
    while q:
        u = q.pop()
        for v in adj[u]:
            if col[v] < 0: col[v] = 1 - col[u]; q.append(v)
            assert col[v] != col[u]
    assert (col >= 0).all(); return E, w, col, np.bincount(E.ravel()).max()

class Last(AbstractObserver):
    which: tuple = eqx.field(static=True); shapes: tuple = eqx.field(static=True)
    def init(self): return [jnp.zeros(s, bool) for s in self.shapes]
    def __call__(self, program, sf, sc, carry, it): return list(sf), [sf[i] for i in self.which]

def go(key, M, K, h, g, T, init=None, L=2):
    D = 3 * M; f = rw.node_fields(3, 2, M, K, h, g).T
    if L == 1: E, w, colour, _ = graph_L1(M, K); f = f[:5 * D + M]
    else: _, E, w, colour, _ = rw.graph(3, 2, M, K)
    n, N = f.shape; hubs = set(range(5 * D, 5 * D + M)); prog, bl = F.build(jax.random.fold_in(key, 1), E.tolist(), w, colour.tolist(), f, hubs, 32, "xoshiro"); k = jax.random.split(key, len(bl) + 1)
    st = [jax.random.bernoulli(k[j], jax.nn.sigmoid(2 * f[np.array(b)])) if init is None else init[np.array(b)] for j, b in enumerate(bl)]
    keep = tuple(j for j, b in enumerate(bl) if b[0] in hubs); obs = Last(keep, tuple((len(b), N) for b in bl))
    mem, out = sample_with_observation(k[-1], prog, SamplingSchedule(1, T, 1), st, [], obs.init(), obs)
    ids = np.concatenate(bl); return jnp.concatenate(out, 1)[:, np.argsort(np.concatenate([bl[j] for j in keep]))], jnp.concatenate(mem)[np.argsort(ids)]

if __name__ == "__main__":
    D, T, R, stage = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; M = D // 3; N = 384
    h, g, lab = pairs(D, N, stage); per = np.random.default_rng(0).permutation(N)
    pos, neg = np.arange(0, N, 6), np.setdiff1d(np.arange(N), np.arange(0, N, 6)); slot = np.arange(N); slot[pos] = np.roll(pos, 1); slot[neg] = np.roll(neg, 25)
    for mode in sys.argv[5].split(","):
        K = 0. if mode == "K0" else 1.; P = np.asarray(rw.marginals(rw.log_R(h, g, 3) + rw.field_f(M, K), K)).T
        def f(k):
            a, b = jax.random.split(k)
            if mode in ("cold", "K0"): return go(a, M, K, h, g, T)[0]
            if mode == "L1": return go(a, M, K, h, g, T, L=1)[0]
            if mode in ("persist", "slot"): return go(a, M, K, h, g, T, go(b, M, K, h, g, 768)[1][:, per if mode == "persist" else slot])[0]
            if mode == "anneal": return go(a, M, K, h, g, T, go(b, M, 0., h, g, 64)[1])[0]          # 64 sweeps at K=0 first (its cost is extra)
        t0 = time.time(); fn = jax.jit(f); Y = [np.packbits(np.asarray(fn(jax.random.key(i))), 0) for i in range(R)]; get = lambda i: np.unpackbits(Y[i], 0, count=T); mt = np.mean([get(i) for i in range(R)], 0); Pc = P - P.mean(); pq = (P * (1 - P)).mean()
        print(f"== {mode} D={D} {stage} P sd {P.std():.3f} sec {time.time() - t0:.0f}")
        for w, S in ((0, 16), (16, 16), (0, 32), (32, 32), (0, 64), (32, 64), (64, 64), (0, 128), (32, 96), (64, 128), (128, 128), (0, 256), (128, 256), (256, 256), (256, 512), (0, 512)):
            if w + S > T: continue
            m = mt[w:w + S].mean(0); q = np.stack([get(i)[w:w + S].mean(0) for i in range(R)]); v = q.var(0, ddof=1).mean()
            print(f"  {w:4d}/{S:4d} bias {(m - P).mean():+.4f} slope {((m - P) * Pc).sum() / (Pc ** 2).sum() + 1:.3f} n_eff {pq / v:.2f} tau {S * v / pq:.1f}")
