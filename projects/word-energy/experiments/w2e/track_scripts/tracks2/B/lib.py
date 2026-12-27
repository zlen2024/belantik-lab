import json, sys, time
from pathlib import Path
import jax, jax.numpy as jnp, numpy as np
import chain as C, rw, rw_fast as F
from thrml import SamplingSchedule
from thrml.block_sampling import sample_with_observation
from thrml.observers import AbstractObserver
import equinox as eqx
OUT = Path(__file__).resolve().parent; c, L = 3, 2
S = json.loads(Path("old_dev_scores.json").read_text())
def best(k): return max(S[k], key=lambda l: np.mean(list(S[k][l].values())))
def emb(D, seed, arm="sampled", K="1.0"):
    lr = float(best(f"{arm}|{D}|{K}"))
    for p in sorted(Path("runs/many").glob(f"{arm}_D{D}_K{K}_J1.0_lr*.json")):
        i = json.loads(p.read_text())
        for n, (s, l) in enumerate(i["configs"]):
            if s == seed and l == lr: return np.load(p.with_suffix(".npz"))["emb"][n]
def dev():
    o = np.load("../sgns_spin_v1/runs/data.npz"); return o["dev_pairs"], o["dev_neg"]
def ev(h, g, sign=None):
    u = rw.log_R(jnp.asarray(h), jnp.asarray(g), c); return u if sign is None else u * jnp.asarray(sign, u.dtype)
def base(M, K, m):
    """hub field giving mean P = m without evidence (m=1/6 is rw.field_f)"""
    from scipy.optimize import brentq
    if m == .5: return 0.
    return brentq(lambda f: float(rw.marginals(jnp.full((1, M), f, jnp.float32), K).mean()) - m, -8, 3, xtol=1e-6)
class Blk(AbstractObserver):
    """+1 counts of the hub block per window of w sweeps."""
    which: int = eqx.field(static=True); w: int = eqx.field(static=True); shape: tuple = eqx.field(static=True)
    def init(self): return (jnp.zeros((), jnp.int32), jnp.zeros(self.shape, jnp.uint8))
    def __call__(self, prog, sf, sc, carry, it):
        n, a = carry; return (n + 1, a.at[n // self.w].add(sf[self.which].astype(jnp.uint8))), None
def graph(M, K, f, h, g, sign=None):
    """fields and couplings; sign[b]=-1: wheel b votes for y=-1 (gadget-hub couplings negated)."""
    names, E, w, colour, sites = rw.graph(c, L, M, K); D = M * c; w = w.copy()
    fl = np.array(rw.node_fields(c, L, M, K, jnp.asarray(h), jnp.asarray(g))); hub = fl[0, 5 * D] - rw.field_f(M, K) / 2
    sg = np.ones(M) if sign is None else np.asarray(sign, float)
    fl[:, 5 * D:5 * D + M] = f / 2 + hub * sg
    for i, (a, b) in enumerate(E):
        if a >= 5 * D or b >= 5 * D:
            x, y = min(a, b), max(a, b)
            if x < 5 * D: w[i] *= sg[y - 5 * D]
    return E, w, colour, fl
def hubs(key, M, K, f, h, g, T, win=32, sign=None):
    """THRML free run from the field initialisation, no warm-up discarded. uint8 (T/win, M, N)."""
    E, w, col, fl = graph(M, K, f, h, g, sign); D = M * c; want = set(range(5 * D, 5 * D + M)); fl = jnp.asarray(fl.T, jnp.float32)
    # the hub ids share one degree class except the two ends -> two blocks: observe with two observers' worth by concatenation
    prog, blocks = F.build(jax.random.fold_in(key, 1), E.tolist(), w, col.tolist(), fl, want, 32, "xoshiro")
    k = jax.random.split(key, len(blocks) + 1); init = [jax.random.bernoulli(k[j], jax.nn.sigmoid(2 * fl[np.array(b)])) for j, b in enumerate(blocks)]
    keep = [j for j, b in enumerate(blocks) if b[0] in want]; ids = np.concatenate([blocks[j] for j in keep]); N = fl.shape[1]
    class O(AbstractObserver):
        def init(s): return (jnp.zeros((), jnp.int32), jnp.zeros((T // win, M, N), jnp.uint8))
        def __call__(s, p, sf, sc, carry, it):
            n, a = carry; return (n + 1, a.at[n // win].add(jnp.concatenate([sf[j] for j in keep]).astype(jnp.uint8))), None
    o = O(); (n, a), _ = sample_with_observation(k[-1], prog, SamplingSchedule(0, T, 1), init, [], o.init(), o)
    return a[:, np.argsort(ids)]
