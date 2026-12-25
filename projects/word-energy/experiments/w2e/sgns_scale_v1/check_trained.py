"""THRML on the placed graph with TRAINED embeddings (old v1 DEV pairs): autocorrelation and sampled vs exact shared-error gradient."""
import json, sys, time
from pathlib import Path
import jax, jax.numpy as jnp, numpy as np
import rw
HERE = Path(__file__).resolve().parent; c, L = 4, 3; K = float(sys.argv[1])
z = np.load(HERE / "../sgns_spin_v1/runs/data.npz"); out = []
def tau_of(y):
    y = y - y.mean((0, 1)); v = (y * y).mean(); t = 1.
    for l in range(1, len(y) // 3):
        r = (y[l:] * y[:-l]).mean() / v
        if r < .03: break
        t += 2 * r
    return float(t)
for D, lr in ((8, .4), (16, .2 if K == .5 else .4), (32, .2)) + (((64, .2),) if K == .5 else ()):
    f = HERE / f"runs/arch_wheel_c4_K{K}_D{D}_lr{lr}.npy"
    if not f.exists(): continue
    emb = np.load(f); M = D // c; rng = np.random.default_rng(3); N = 96
    i = rng.integers(0, len(z["dev_pairs"]), N); w, x = z["dev_pairs"][i].T.copy(); neg = rng.random(N) < 5 / 6; x[neg] = rng.choice(1000, neg.sum(), p=z["noise"])
    h, g = jnp.asarray(emb[0][w]), jnp.asarray(emb[1][x]); label = jnp.asarray(~neg, jnp.float32)
    y = np.asarray(jax.jit(lambda k: rw.draw(k, c, L, M, K, h, g, None, 200, 500)[:, :, 5 * D:5 * D + M])(jax.random.key(0)), float)
    ex = np.asarray(rw.marginals(rw.log_R(h, g, c) + rw.field_f(M, K), K)).mean(1)
    res = dict(K=K, D=D, spins=len(rw.graph(c, L, M, K)[0]), tau=tau_of(y), exact_P_spread=float(ex.std()))
    eh, eg = rw.pooled_grad(K, c)(None, h, g, label)
    for W, S in ((16, 32), (64, 64)):
        t = time.time(); fn = jax.jit(rw.sampled_grad(K, c, L, (W, S), (W * 2, S)))
        sh, sg = map(np.asarray, fn(jax.random.key(5), h, g, label)); e = np.c_[eh, eg]; q = np.c_[sh, sg]
        P = np.asarray(jax.jit(lambda k: rw.draw(k, c, L, M, K, h, g, None, W * 2, S)[:, :, 5 * D:5 * D + M])(jax.random.key(6)), float).mean((0, 2))
        res[f"s{S}"] = dict(grad_slope=float((q * e).sum() / (e * e).sum()), grad_noise_rms=float(((q - e) ** 2).mean() ** .5), grad_rms=float((e ** 2).mean() ** .5),
                            corr=float(np.corrcoef(q.ravel(), e.ravel())[0, 1]), P_bias=float((P - ex).mean()), P_noise=float(((P - ex) ** 2).mean() ** .5), seconds=round(time.time() - t, 1))
    out.append(res); print(json.dumps(res), flush=True)
    (HERE / f"check_trained_K{K}.json").write_text(json.dumps(out, indent=1))
