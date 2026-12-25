"""G5 with the final sampler (rw_fast, direct edge in the clamped phases) on trained embeddings, 512 old-DEV pairs, R independent repeats.
python check_final.py D embedding.npz|npy index repeats"""
import sys, json, time
import jax, jax.numpy as jnp, numpy as np
import rw, rw_fast as F
from train_many import SCHED
D, p, ix, R = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); c, L, K, N = 4, 3, .5, 512; M = D // c
z = np.load("../sgns_spin_v1/runs/data.npz"); e = np.load(p); emb = e["emb"][ix] if p.endswith("npz") else e; rng = np.random.default_rng(3)
i = rng.integers(0, len(z["dev_pairs"]), N); w, x = z["dev_pairs"][i].T.copy(); neg = rng.random(N) < 5 / 6; x[neg] = rng.choice(1000, neg.sum(), p=z["noise"])
h, g = jnp.asarray(emb[0][w]), jnp.asarray(emb[1][x]); lab = jnp.asarray(~neg, jnp.float32); r8 = lambda v: [round(float(np.mean(v)), 4), round(float(np.std(v, ddof=1) / len(v) ** .5), 4)]
ex = np.concatenate(rw.pooled_grad(K, c)(None, h, g, lab), 1); P = np.asarray(rw.readout(h, g, K, c)); G = jax.jit(F.sampled_grad(K, c, L, **SCHED)); H = jax.jit(lambda k: F.free_hub_mean(k, c, L, M, K, h, g, SCHED["warm_free"], SCHED["S_free"])); t = time.time()
q = np.stack([np.concatenate(G(jax.random.key(100 + r), h, g, lab), 1) for r in range(R)]); Ps = np.stack([np.asarray(H(jax.random.key(900 + r))) for r in range(R)]); b = np.ptp(P) and P - P.mean()
rw.J = 0.; G0 = jax.jit(F.sampled_grad(K, c, L, **SCHED)); q0 = np.stack([np.concatenate(G0(jax.random.key(r), h, g, lab), 1) for r in range(6)]); H0 = np.asarray(F.free_hub_mean(jax.random.key(5), c, L, M, K, h, g, 64, 2048)); rw.J = 1.
out = dict(D=D, embedding=p, index=ix, sampler="rw_fast", schedule=SCHED, pairs=N, repeats=R, grad_slope=r8((q * ex).sum((1, 2)) / (ex * ex).sum()), noise_over_signal=round(float((((q - ex) ** 2).mean() / (ex ** 2).mean()) ** .5), 3),
           P_bias=r8((Ps - P).mean(1)), P_slope=r8((Ps * b).sum(1) / (b * b).sum()), J0_grad_slope=r8((q0 * ex).sum((1, 2)) / (ex * ex).sum()), J0_hub_mean=round(float(H0.mean()), 4), seconds=round(time.time() - t))
print(json.dumps(out), flush=True); open("check_final.jsonl", "a").write(json.dumps(out) + "\n")
