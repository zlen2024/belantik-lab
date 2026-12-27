"""Hub trajectories of the free phase: bias(t), slope(t), variance of the S-mean, for different starts. THRML."""
import sys, json, time; sys.path[:0] = ["."]
import chain as C, rw, rw_fast as F, jax, jax.numpy as jnp, numpy as np
from thrml import SamplingSchedule
from thrml.block_sampling import sample_with_observation
from thrml.observers import AbstractObserver
import equinox as eqx

class Traj(AbstractObserver):
    which: tuple = eqx.field(static=True)
    def init(self): return None
    def __call__(self, program, state_free, state_clamped, carry, iteration): return None, [state_free[i] for i in self.which]

def traj(key, M, K, h, g, T, init=None, fields_K=None):
    """hub spins at sweeps 1..T, (T, M, N) bool, and the final state per node."""
    _, E, w, colour, _ = rw.graph(3, 2, M, K); D = 3 * M; f = rw.node_fields(3, 2, M, K, h, g).T; n = f.shape[0]
    hubs = set(range(5 * D, 5 * D + M)); prog, blocks = F.build(jax.random.fold_in(key, 1), E.tolist(), w, colour.tolist(), f, hubs, 32, "xoshiro")
    k = jax.random.split(key, len(blocks) + 1)
    st = [jax.random.bernoulli(k[j], jax.nn.sigmoid(2 * f[np.array(b)])) if init is None else init[np.array(b)] for j, b in enumerate(blocks)]
    keep = tuple(j for j, b in enumerate(blocks) if b[0] in hubs); obs = Traj(keep)
    # T sweeps observed, then the last state is rebuilt from a full observer
    full = Traj(tuple(range(len(blocks))))
    _, out = sample_with_observation(k[-1], prog, SamplingSchedule(1, T, 1), st, [], None, obs)
    got = np.concatenate([blocks[j] for j in keep]); y = jnp.concatenate(out, 1)[:, np.argsort(got)]
    return y

def pairs(D, N, stage):
    o = np.load("../sgns_spin_v1/runs/data.npz"); fit, noise = o["fit_pairs"], o["noise"]; r = np.random.default_rng(3)
    if stage == "init": e = np.random.default_rng([0, 1]).normal(0, .1, (2, 1000, D)).astype(np.float32)
    else: e = np.load("runs/many/" + {24: "sampled_D24_K1.0_J1.0_lr.4_s012", 48: "sampled_D48_K1.0_J1.0_lr.28_s012"}[D] + ".npz")["emb"][0]
    w, x = fit[r.integers(0, len(fit), N)].T.copy(); neg = np.arange(N) % 6 != 0; x[neg] = r.choice(1000, neg.sum(), p=noise)
    return jnp.asarray(e[0][w]), jnp.asarray(e[1][x]), jnp.asarray(~neg, jnp.float32)

if __name__ == "__main__":
    D, T, R, stage = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; M = D // 3; N = 384; K = 1.
    h, g, lab = pairs(D, N, stage); P = np.asarray(rw.marginals(rw.log_R(h, g, 3) + rw.field_f(M, K), K)).T      # (M, N)
    fn = jax.jit(lambda k: traj(k, M, K, h, g, T)); t0 = time.time()
    Y = np.stack([np.packbits(np.asarray(fn(jax.random.key(i))), 0) for i in range(R)]); get = lambda i: np.unpackbits(Y[i], 0, count=T)
    Pc = P - P.mean(); mt = np.mean([get(i) for i in range(R)], 0)                      # (T, M, N)
    print(f"D={D} {stage} P mean {P.mean():.3f} sd {P.std():.3f}", "sec %.0f" % (time.time() - t0))
    for a, b in ((0, 1), (1, 8), (8, 16), (16, 32), (32, 64), (64, 128), (128, 256), (256, 512), (512, T)):
        m = mt[a:b].mean(0); s = "sweeps %d-%d: bias %+.4f" % (a, b, (m - P).mean())
        print(s + ("" if P.std() < .02 else "  slope %.3f" % (((m - P) * Pc).sum() / (Pc ** 2).sum() + 1)))
    pq = (P * (1 - P)).mean()
    for w, S in ((256, 512), (256, 256), (256, 128), (128, 256), (128, 128), (64, 128), (64, 64), (32, 64), (32, 32), (512, 1024)):
        if w + S > T: continue
        q = np.stack([get(i)[w:w + S].mean(0) for i in range(R)]); v = q.var(0, ddof=1).mean(); vm = q.mean(1).var(0, ddof=1).mean() 
        print(f"warm {w} S {S}: bias {(q - P).mean():+.4f} n_eff {pq / v:.2f} tau_int {S * v / pq:.1f}  var(mean over hubs)*M/var(hub) {vm * M / v:.2f}")
