"""Same layout as graph_before.png for D=8, with learned fields: one real pair, sampled arm seed 0. Plus the distribution of learned |field|."""
import json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, jax.numpy as jnp
import chain, rw
i = json.load(open("runs/many/sampled_D24_K1.0_J1.0_lr.4_s012.json")); e = np.load("runs/many/sampled_D24_K1.0_J1.0_lr.4_s012.npz")["emb"][0]; assert i["configs"][0] == [0, .4]; z = np.load("../sgns_scale_v1/runs/data.npz"); w, x = z["fit_pairs"][0]
nm, E, W, col, S = rw.graph(3, 2, 8, 1.); f = np.asarray(rw.node_fields(3, 2, 8, 1., jnp.asarray(e[0][w][None]), jnp.asarray(e[1][x][None])))[0]; m = 1.5
fig, ax = plt.subplots(2, 1, figsize=(15, 13), height_ratios=[3, 1]); a = ax[0]
for (u, v), j in zip(E, W): a.plot(*zip(S[u], S[v]), color="#2f855a" if j > 0 else "#c53030", lw=.6 + 1.3 * abs(j), zorder=1)
q = a.scatter(*zip(*[S[i] for i in range(len(nm))]), c=f, cmap="coolwarm", vmin=-m, vmax=m, s=70, edgecolors="black", zorder=2)
for i, n in enumerate(nm): a.text(*S[i], n, ha="center", va="center", fontsize=4, zorder=3)
fig.colorbar(q, ax=a, label="field h (skala dipotong pada ±1.5)"); a.set_aspect("equal")
a.set_title(f"Selepas latihan THRML, D = 24, seed 0, satu pasangan FIT (id {w}, {x}). Field s dan t dipelajari; coupling tetap (hijau J>0, merah J<0, lebar = |J|)\nIdeal Z1 grid, not a chip run. |J| terkecil {abs(W).min():.2f}, terbesar {abs(W).max():.2f}; tiada coupling < 0.05", fontsize=10)
for k, l in ((0, "perkataan tengah (s)"), (1, "konteks (t)")): ax[1].hist(e[k].ravel(), 80, alpha=.6, label=l)
ax[1].legend(); ax[1].set_xlabel("field yang dipelajari"); ax[1].set_ylabel("bilangan"); ax[1].set_title(f"Semua 48,000 parameter: |field| < 0.05 bagi {100 * (abs(e) < .05).mean():.1f}%", fontsize=10); fig.tight_layout(); fig.savefig("graph_after.png", dpi=100)
print(abs(W).min(), abs(e).max())
