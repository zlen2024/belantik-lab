"""Old v1 DEV gain of saved wheel embeddings (diagnosis): python eval_old.py file.npz ..."""
import sys, numpy as np, jax, jax.numpy as jnp, rw
z = np.load("../sgns_spin_v1/runs/data.npz"); d, n = z["dev_pairs"], z["dev_neg"]
def gain(e, K=.5):
    f = jax.jit(lambda a, b: rw.readout(a, b, K, 4)); s = f(e[0][d[:, 0]], e[1][d[:, 1]])
    return float(np.mean([float(((s > t) + .5 * (s == t)).mean()) for t in (f(e[0][d[:, 0]], e[1][n[:, k]]) for k in range(n.shape[1]))])) - .5
for p in sys.argv[1:]:
    e = np.load(p); e = jnp.asarray(e["emb"] if p.endswith("npz") else e); print(p, round(gain(e), 4), "rms", float((e ** 2).mean() ** .5), flush=True)
