"""Distribution checks of rw_fast against stock THRML (conditionals) and closed forms. python check.py D reps [rng]"""
import sys, json; sys.path.insert(0, "../../../.tmp/tracks/E")
import jax, jax.numpy as jnp, numpy as np
from thrml import Block, SpinNode
from thrml.block_sampling import sample_single_block
from thrml.models import IsingEBM, IsingSamplingProgram, SpinGibbsConditional
import rw, rw_fast as F
D, R = int(sys.argv[1]), int(sys.argv[2]); rng = sys.argv[3] if len(sys.argv) > 3 else "xoshiro"; M = D // 4; r = np.random.default_rng(0); T = np.tanh(rw.J)
out = lambda **k: print(json.dumps({"D": D, "rng": rng, **{a: (round(float(b), 5) if not isinstance(b, str) else b) for a, b in k.items()}}), flush=True)

class Spy(SpinGibbsConditional):
    def sample_given_parameters(self, key, p, s, sd): return jax.nn.sigmoid(2 * p), s
class Spy2(F.OddsGibbs):
    def sample(self, key, i, a, st, s, sd): return 1 / (1 + self.odds(i, a, st)), s

def kernel(E, w, colour, f, name):
    """P(spin=+1 | rest) of every node in both programs, for random states; and equality of the update order."""
    n, N = f.shape; ns = [SpinNode() for _ in range(n)]; x = r.random((n, N)) < .5
    ids = [[i for i in range(n) if colour[i] == c] for c in (0, 1)]; A = np.zeros((n, N)); B = np.zeros((n, N)); k = jax.random.key(0)
    for j in range(N):
        p = IsingSamplingProgram(IsingEBM(ns, [(ns[u], ns[v]) for u, v in E], f[:, j], jnp.asarray(w, f.dtype), jnp.array(1., f.dtype)), [Block([ns[i] for i in b]) for b in ids], [])
        for b, I in enumerate(ids):
            p.samplers[b] = Spy(); A[I, j] = sample_single_block(k, [jnp.asarray(x[I2, j]) for I2 in ids], [], p, b, None)[0]
    p, blocks = F.build(k, E, w, colour, f, {0}, 32, "keep")
    for b, I in enumerate(blocks):
        p.samplers[b] = Spy2(); B[I] = sample_single_block(k, [jnp.asarray(x[I2]) for I2 in blocks], [], p, b, None)[0]
    order = [sorted(sum((blocks[i] for i in g), [])) for g in p.gibbs_spec.sampling_order]; assert order == ids, "update order differs"
    print("kernel", name, "max|dP| = %.2e" % abs(A - B).max(), "nodes", n, "states", N, "P range %.4f..%.4f" % (A.min(), A.max()), "sd %.3f" % A.std(), "control (shuffled states) %.2f" % abs(A - np.roll(B, 1, 1)).max(), flush=True)

names, E, w, colour, _ = rw.graph(4, 3, M, .5); h, g = (jnp.asarray(r.normal(0, .8, (6, D)), jnp.float32) for _ in range(2))
kernel(E.tolist(), w, colour.tolist(), rw.node_fields(4, 3, M, .5, h, g).T, "free")
A1 = np.arctanh(np.sqrt(T)); f = jnp.concatenate([h, g, 0 * h], 1).T
kernel([(i, 2 * D + i % D) for i in range(2 * D)], np.full(2 * D, A1), [1] * 2 * D + [0] * D, f, "on")

if R == 0: sys.exit()
N = 1536; h, g = (jnp.asarray(r.normal(0, .6, (N, D)), jnp.float32) for _ in range(2)); th, tg = (np.tanh(np.asarray(x, float)) for x in (h, g)); q = 1 + T * th * tg
def exact_var(S):
    """Variance of the mean of S successive s (and t) samples of the s-a-t chain in equilibrium, from its 4-state transition matrix."""
    v = np.array([(s, t) for s in (-1, 1) for t in (-1, 1)]); P = np.zeros((N, D, 4, 4)); H, G_ = (np.asarray(x, float) for x in (h, g)); sg = lambda x: 1 / (1 + np.exp(-2 * x))
    for a in (-1, 1):
        pa = sg(a * A1 * v.sum(1)); ps = sg(v[:, 0] * (H[..., None] + A1 * a)) * sg(v[:, 1] * (G_[..., None] + A1 * a)); P += pa[:, None] * ps[..., None, :]
    pi = np.exp(H[..., None] * v[:, 0] + G_[..., None] * v[:, 1]) * (1 + T * v.prod(1)); pi /= pi.sum(-1, keepdims=True); o = []
    for x in v.T:
        z = x - (pi @ x)[..., None]; y = z; tot = (pi * z * z).sum(-1)
        for l in range(1, min(S, 200)):
            y = np.einsum("...ij,...j->...i", P, y); tot += 2 * (1 - l / S) * (pi * z * y).sum(-1)
        o.append(tot / S)
    return np.concatenate(o, 1)
for on, ref, S in ((True, np.c_[(th + T * tg) / q, (tg + T * th) / q], 1024), (False, np.c_[th, tg], 512)):
    fn = jax.jit(lambda k: F.clamped_moments(k, h, g, on, 32 if on else 0, S, 32, rng)); m = np.stack([np.asarray(fn(jax.random.key(i)), float) for i in range(R)]); e = m - ref
    var = exact_var(S) if on else (1 - ref ** 2) / S; n = R * e[0].size
    out(check="on" if on else "off", slope=(m.mean(0) * ref).sum() / (ref ** 2).sum(), slope_se=(var * ref ** 2).sum() ** .5 / R ** .5 / (ref ** 2).sum(), bias=e.mean(), bias_se=(var.mean() / n) ** .5,
        rms_z=((e.mean(0) ** 2 * R / var).mean()) ** .5, inflation=(e ** 2).mean() / (1 - ref ** 2).mean() * S, inflation_exact=var.mean() / (1 - ref ** 2).mean() * S, var_ratio=(e ** 2 / var).mean(),
        neighbour_corr=(e[:, :-1] * e[:, 1:]).mean() / (e ** 2).mean())
ex = np.asarray(rw.readout(h, g, .5, 4), float)
new = jax.jit(lambda k: F.free_hub_mean(k, 4, 3, M, .5, h, g, 64, 128, 32, rng)); old = jax.jit(lambda k: rw.draw(k, 4, 3, M, .5, h, g, None, 64, 128)[:, :, 5 * D:5 * D + M].mean((0, 2), dtype=jnp.float32))
for nm, fn, n in (("free new", new, R), ("free old", old, max(R // 4, 3))):
    m = np.stack([np.asarray(fn(jax.random.key(i)), float) for i in range(n)]); e = m - ex; c = ex - ex.mean(); a = (m * c).sum(1) / (c * c).sum()
    out(check=nm, reps=str(n), slope=a.mean(), slope_se=a.std(ddof=1) / n ** .5, bias=e.mean(), bias_se=e.mean(0).std() / N ** .5, noise_rms=(e ** 2).mean() ** .5)
lab = jnp.tile(jnp.arange(6) == 0, 256).astype(jnp.float32); e = jnp.concatenate(rw.pooled_grad(.5, 4)(None, h, g, lab), 1)
for nm, G_, n in (("grad new", F.sampled_grad(.5, 4, 3, rng=rng), R), ("grad old", rw.sampled_grad(.5, 4, 3), max(R // 4, 3))):
    fn = jax.jit(G_); x = np.stack([np.asarray(jnp.concatenate(fn(jax.random.key(50 + i), h, g, lab), 1), float) for i in range(n)]); a = (x * np.asarray(e)).sum((1, 2)) / float((e * e).sum())
    out(check=nm, reps=str(n), slope=a.mean(), slope_se=a.std(ddof=1) / n ** .5, noise_over_signal=(((x - np.asarray(e)) ** 2).mean() / float((e ** 2).mean())) ** .5)
