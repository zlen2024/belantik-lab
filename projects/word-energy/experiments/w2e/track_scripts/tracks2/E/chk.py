"""Surrogate against (a) saved embeddings scored with the same subset, (b) gradient noise of the real sampler."""
import sys; sys.path[:0] = [".", "../../../.tmp/tracks2/E"]
from sur import *; from hub import pairs
for D, l in ((24, ".28"), (24, ".4"), (48, ".28"), (48, ".4")):
    E = np.load(f"runs/many/sampled_D{D}_K1.0_J1.0_lr{l}_s012.npz")["emb"]; print("real sampled", D, l, [round(gain(e, False), 4) for e in E], flush=True)
P = {24: (1024, 512, .0015, .984, 8.35), 48: (1024, 512, -.003, .92, 7.2)}
sm = {24: ((128, 64, 64, 128), (128, 64, -.0139, .837, 3.25)), 48: ((128, 64, 64, 128), (128, 64, -.0186, .664, 3.14))}
for D in (24, 48):
    h, g, lab = pairs(D, 384, "trained"); ex = np.concatenate(grad_fn(D, None)(None, h, g, lab), 1)
    ref = np.concatenate(rw.own_grad(1., 3)(None, h, g, lab), 1); print("exact fb vs rw.own_grad max diff", abs(ex - ref).max())
    for tag, F1 in (("real 1024/512/256+512", C.sampled_own(1., **C.SCHED)), ("surr", grad_fn(D, P[D])), ("real 128/64/64+128", C.sampled_own(1., 128, 64, 128, 32, 64)), ("surr", grad_fn(D, sm[D][1]))):
        f = jax.jit(F1); q = np.stack([np.concatenate(f(jax.random.key(a), h, g, lab), 1) for a in range(12)]); m = q.mean(0); n = (q.var(0, ddof=1).mean() / (ex ** 2).mean()) ** .5
        print(f"D={D} {tag}: noise/signal {n:.3f} slope {(m * ex).sum() / (ex ** 2).sum():.4f}", "by label pos/neg noise", [round(float((q.var(0, ddof=1)[np.asarray(lab) == v].mean() / (ex ** 2).mean()) ** .5), 3) for v in (1, 0)], flush=True)
