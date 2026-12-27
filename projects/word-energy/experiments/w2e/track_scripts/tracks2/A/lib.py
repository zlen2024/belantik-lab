"""Free gadget + label-clamped gadget (same couplings, only the hub bias differs) in ONE THRML program, with per-sweep counters."""
import sys; sys.path.insert(0, "C:/Users/MuhamadDanielHakimiB/Desktop/master/projects/word-energy/.tmp/tracks2/A")
import jax, jax.numpy as jnp, numpy as np, equinox as eqx, chain as C, rw, rw_fast as F
from thrml import SamplingSchedule
from thrml.block_sampling import sample_with_observation
from thrml.observers import AbstractObserver
c, L, K = 3, 2, 1.; CLAMP = 12.

class Gate(AbstractObserver):
    inv: jax.Array; lab: jax.Array; D: int = eqx.field(static=True); n: int = eqx.field(static=True); M: int = eqx.field(static=True)
    def init(self):
        N = self.lab.shape[0]; z = lambda a: jnp.zeros((a, N), jnp.int32)
        return dict(free=z(2*self.D), clamp=z(2*self.D), gate=z(2*self.D), gfree=z(2*self.D), y=z(self.M))
    def __call__(self, program, sf, sc, q, it):
        x = jnp.concatenate(sf)[self.inv]; D, n = self.D, self.n; s = x[:2*D]; r = x[n:n+2*D]; y = x[5*D:5*D+self.M]
        g = jnp.tile(jnp.repeat(y != self.lab[None], c, 0), (2, 1))
        return dict(free=q["free"]+s, clamp=q["clamp"]+r, gate=q["gate"]+(g & s).astype(jnp.int32)-(g & r), gfree=q["gfree"]+(g & s), y=q["y"]+y), None

def phases(key, h, g, label, warm, S, crn=False, init=None):
    """Counts of +1 over S sweeps. crn: both copies get the same uniform numbers and the same start."""
    N, D = h.shape; M = D//c; _, E, w, col, _ = rw.graph(c, L, M, K); n = len(col); f = rw.node_fields(c, L, M, K, h, g).T; lab = label > .5
    f2 = f.at[5*D:5*D+M].add(jnp.where(lab, CLAMP, -CLAMP)[None]); E2 = np.r_[E, E+n]
    prog, blocks = F.build(jax.random.fold_in(key, 1), E2.tolist(), np.r_[w, w], np.r_[col, col].tolist(), jnp.concatenate([f, f2]), set(), 32, "xoshiro")
    order = np.concatenate(blocks); inv = np.argsort(order); ff = jnp.concatenate([f, f2]); u = jax.random.uniform(jax.random.fold_in(key, 2), (n, N)); u = jnp.concatenate([u, u if crn else jax.random.uniform(jax.random.fold_in(key, 3), (n, N))])
    x0 = u < jax.nn.sigmoid(2*ff)
    if crn:   # lanes of copy 2 := lanes of copy 1 (same spin, same chain)
        seeds = [s.seed for s in prog.samplers]; full = [jnp.concatenate([s[k] for s in seeds])[inv] for k in range(4)]; full = [jnp.concatenate([a[:n], a[:n]]) for a in full]
        prog = eqx.tree_at(lambda p: [s.seed for s in p.samplers], prog, [tuple(a[np.array(b)] for a in full) for b in blocks])
    obs = Gate(jnp.asarray(inv), lab, D, n, M)
    q, _ = sample_with_observation(jax.random.fold_in(key, 4), prog, SamplingSchedule(warm, S, 1), [x0[np.array(b)] for b in blocks], [], obs.init(), obs)
    return q

def pairs(kind, D, N, seed=3):
    """1/6 positives. trained: sampled lr .28 seed 0. early: random init N(0,.1). OLD v1 DEV pairs."""
    o = np.load("../sgns_spin_v1/runs/data.npz"); r = np.random.default_rng(seed)
    e = np.load(f"runs/many/sampled_D{D}_K1.0_J1.0_lr.28_s012.npz")["emb"][0] if kind == "trained" else np.random.default_rng([0, 1]).normal(0, .1, (2, 1000, D)).astype(np.float32)
    i = r.integers(0, len(o["dev_pairs"]), N); w, x = o["dev_pairs"][i].T.copy(); neg = r.random(N) < 5/6; x[neg] = r.choice(1000, neg.sum(), p=o["noise"])
    return jnp.asarray(e[0][w]), jnp.asarray(e[1][x]), jnp.asarray(~neg, jnp.float32)
