import sys; from readout import *; import big as G; from pipe import dev_set
d, n, _ = dev_set(5000); e = emb(0); N = 20000; i = dict(arm="reads", K=1.25, D=48, step=-14.); E = np.load(S5 / "runs/reads_D48_K1.25_J1.0_st-14.0_p4792320_s0.npz")["emb"][0]
std = G.auc(E, i, d[:N], n[:N, :4]).mean(); a = np.concatenate([d[:N, 0]] * 5); b = np.concatenate([d[:N, 1]] + [n[:N, k] for k in range(4)]); g = lambda s: float(np.mean([(s[:N] > s[k * N:(k + 1) * N]) + .5 * (s[:N] == s[k * N:(k + 1) * N]) for k in range(1, 5)]) - .5); x = exact(e[0], e[1], a, b); print("host formula", round(float(std), 4), "aux exact", round(g(x), 4), flush=True)
for S in (64, 256, 1024):
    t = time.time(); s = sampled(jax.random.key(S), e[0], e[1], a, b, S); y = s / S; print(S, "gain", round(g(s), 4), "ratio", round(g(s) / std, 3), "slope", round(float(np.polyfit(x, y, 1)[0]), 4), "bias", round(float((y - x).mean()), 4), "noise/signal", round(float((y - x).std() / x.std()), 2), f"{time.time() - t:.0f}s", flush=True)
s = sampled(jax.random.key(1), e[0], e[1], a, b, 256, on=0.); print("couplings off, 256: gain", round(g(s), 4))
