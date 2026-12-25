"""G5: bias of the THRML-only gradient. 512 trained old-DEV pairs, R independent repeats, so noise averages out.
python check_g5.py D lr clamp_warm free_warm samples repeats"""
import sys, json, time
from pathlib import Path
import jax, jax.numpy as jnp, numpy as np
import rw
HERE = Path(__file__).resolve().parent; c, L, K = 4, 3, .5
D, lr, cw, fw, S, R = int(sys.argv[1]), sys.argv[2], *map(int, sys.argv[3:7]); M = D // c; N = 512
z = np.load(HERE / "../sgns_spin_v1/runs/data.npz"); emb = np.load(HERE / f"runs/arch_wheel_c4_K0.5_D{D}_lr{lr}.npy"); rng = np.random.default_rng(3)
i = rng.integers(0, len(z["dev_pairs"]), N); w, x = z["dev_pairs"][i].T.copy(); neg = rng.random(N) < 5 / 6; x[neg] = rng.choice(1000, neg.sum(), p=z["noise"])
h, g = jnp.asarray(emb[0][w]), jnp.asarray(emb[1][x]); lab = jnp.asarray(~neg, jnp.float32)
P = np.asarray(rw.readout(h, g, K, c)); e = np.concatenate(rw.pooled_grad(K, c)(None, h, g, lab), 1); mom = e / (P - np.asarray(lab))[:, None]
def one(k):
    k = jax.random.split(k, 3); spin = lambda a: 2. * a.astype(jnp.float32) - 1
    on = spin(rw.draw(k[0], c, L, M, K, h, g, 1, cw, S)[:, :, :2 * D]).mean(0); off = spin(rw.draw(k[1], c, L, M, K, h, g, -1, cw, S)[:, :, :2 * D]).mean(0)
    return rw.draw(k[2], c, L, M, K, h, g, None, fw, S)[:, :, 5 * D:5 * D + M].mean((0, 2), dtype=jnp.float32), on - off
f = jax.jit(one); t = time.time(); Ps, ms = map(np.array, zip(*[jax.device_get(f(jax.random.key(100 + r))) for r in range(R)]))
q = (Ps - np.asarray(lab))[:, :, None] * ms; sl = lambda a, b: float((a * b).sum() / (b * b).sum()); cen = P - P.mean()
reps = lambda v: [round(float(np.mean(v)), 4), round(float(np.std(v, ddof=1) / R ** .5), 4)]
out = dict(D=D, clamp_warm=cw, free_warm=fw, samples=S, repeats=R, pairs=N, grad_slope=reps([sl(a, e) for a in q]), P_bias=reps([float((a - P).mean()) for a in Ps]),
           P_slope=reps([float((cen * a).sum() / (cen * cen).sum()) for a in Ps]), moment_slope=reps([sl(a, mom) for a in ms]), grad_noise=float(((q - e) ** 2).mean() ** .5), grad_rms=float((e ** 2).mean() ** .5),
           P_noise=float(((Ps - P) ** 2).mean() ** .5), P_spread=float(P.std()), seconds=round(time.time() - t))
print(json.dumps(out), flush=True)
with open(HERE / "check_g5.jsonl", "a") as fo: fo.write(json.dumps(out) + "\n")
