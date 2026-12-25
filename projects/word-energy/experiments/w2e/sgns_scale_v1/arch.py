"""Architecture choice by exact gradient on the OLD v1 DEV (already seen, so diagnosis only).
python arch.py arm c K D lr   (arm: w2v | wheel)"""
import sys, time, json
import jax, jax.numpy as jnp, numpy as np
import blocks as B, rw
K_NEG, BATCH, V = 5, 256, 1000
arm, c, K, D, lr = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5])
z = np.load("../sgns_spin_v1/runs/data.npz"); fit, noise = z["fit_pairs"], z["noise"]; POS = int(__import__("os").environ.get("POS", 600000)); steps = POS // BATCH; r = np.random.default_rng([0, 2])
pos = fit[r.integers(0, len(fit), (steps, BATCH))]; neg = r.choice(V, (steps, BATCH, K_NEG), p=noise)
w = jnp.asarray(np.repeat(pos[..., :1], K_NEG + 1, 2).reshape(steps, -1)); ctx = jnp.asarray(np.concatenate([pos[..., 1:], neg], 2).reshape(steps, -1))
label = jnp.tile(jnp.arange(K_NEG + 1) == 0, BATCH).astype(jnp.float32); lrs = jnp.asarray(lr * (1 - np.arange(steps) / steps).clip(1e-3), jnp.float32)
grad = B.w2v_grad(B.OFFSET) if arm == "w2v" else rw.pooled_grad(K, c)
if arm == "wheel":
    rw.field_f(D // c, K)
def step(p, x):
    w_, c_, lr_ = x; dh, dg = grad(None, p[0][w_], p[1][c_], label)
    return (p[0].at[w_].add(-lr_ * dh), p[1].at[c_].add(-lr_ * dg)), None
p = tuple(jnp.asarray(x, jnp.float32) for x in np.random.default_rng([0, 1]).normal(0, .1, (2, V, D)))
t = time.time(); p = jax.block_until_ready(jax.jit(lambda p: jax.lax.scan(step, p, (w, ctx, lrs))[0])(p)); sec = time.time() - t
d, dn = z["dev_pairs"], z["dev_neg"]
def auc(f):
    f = jax.jit(f); s = lambda a, b: np.concatenate([np.asarray(f(p[0][a[i:i + 100000]], p[1][b[i:i + 100000]])) for i in range(0, len(a), 100000)])
    sp = s(d[:, 0], d[:, 1])[:, None]; sn = s(np.repeat(d[:, 0], dn.shape[1]), dn.ravel()).reshape(dn.shape)
    return float(((sp > sn) + .5 * (sp == sn)).mean())
out = dict(arm=arm, c=c, K=K, D=D, lr=lr, seconds=round(sec, 1))
if arm == "w2v":
    out["gain"] = auc(lambda h, g: (h * g).sum(-1)) - .5
else:
    out["gain"] = auc(lambda h, g: rw.readout(h, g, K, c)) - .5
    out["gain_hostsum"] = auc(lambda h, g: rw.log_R(h, g, c).sum(-1)) - .5
np.save(f"runs/arch_{arm}_c{c}_K{K}_D{D}_lr{lr}.npy", np.stack([np.asarray(p[0]), np.asarray(p[1])])); print(json.dumps(out), flush=True)
