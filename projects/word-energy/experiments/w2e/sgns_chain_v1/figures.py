import json, chain as C, rw, graphs as G, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
COL = dict(s="#2b6cb0", t="#c05621", a="#a0aec0", b="#a0aec0", c="#cbd5e0", y="#276749", r="#805ad5"); LAB = dict(s="s: perkataan tengah (24, field dilatih)", t="t: konteks (24, field dilatih)", a="a,b,c: pembantu (72, tetap)", y="y: hub (8, tetap)", r="r: relay (7)")
nm, E, w, col, S = rw.graph(3, 2, 8, 1.); deg = np.bincount(E.ravel()); fig, ax = plt.subplots(2, 1, figsize=(17, 17), height_ratios=[1.1, 1])
def draw(a, keep, size, fs):
    for (u, v), j in zip(E, w):
        if u in keep and v in keep: ch = nm[u][0] in "yr" and nm[v][0] in "yr"; a.plot(*zip(S[u], S[v]), color="#805ad5" if ch else "#2f855a" if j > 0 else "#c53030", lw=2.4 if ch else 1, zorder=1)
    for i in keep:
        a.scatter(*S[i], c=COL[nm[i][0]], s=size, edgecolors="black", linewidths=1.5 if col[i] else .3, marker="s" if nm[i][0] == "y" else "o", zorder=2)
        if fs: a.text(*S[i], nm[i], ha="center", va="center", fontsize=fs, color="black" if nm[i][0] in "abc" else "white", zorder=3)
    a.set_aspect("equal")
draw(ax[0], range(len(nm)), 45, 0); [ax[0].scatter([], [], c=COL[k], label=v) for k, v in LAB.items()]; ax[0].legend(fontsize=9)
ax[0].set_title(f"Rantai kuat, D = 24: SEMUA {len(nm)} spin, {len(E)} edge, degree {deg.min()}/{deg.mean():.2f}/{deg.max()}, dua warna, sijil Z1 ideal lulus. Ideal Z1 grid, not a chip run", fontsize=11)
z = [i for i, n in enumerate(nm) if (n[0] in "stabc" and int(n[1:]) < 6) or n in ("y0", "y1", "r0_0")]; draw(ax[1], z, 420, 8)
ax[1].set_title(f"Zoom: 2 daripada 8 wheel (3 dimensi setiap satu). Ungu = rantai hub K = 1 (setiap edge {np.arctanh(np.tanh(1.) ** .5):.3f}); hijau J>0, merah J<0. 0 coupling dilatih; hanya field s dan t", fontsize=11)
fig.tight_layout(); fig.savefig("graph_before.png", dpi=80)
json.dump(dict(label="ideal Z1 grid, not a chip run", nodes=[dict(name=n, role=n[0], xy=S[i]) for i, n in enumerate(nm)], edges=[dict(u=nm[u], v=nm[v], J=float(j), trained=False) for (u, v), j in zip(E, w)]), open("graph.json", "w"))
