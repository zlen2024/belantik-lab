"""Pre-training graph of the no-chain arm: every spin and edge at its ideal Z1 site, with a zoom of one wheel."""
import sys, json; from pathlib import Path; H = Path(__file__).resolve().parent; sys.path[:0] = [str(H.parent / "sim9_v1"), str(H), str(H.parents[2] / "scripts")]
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; from sim import rw; from w2e_z1_layout import certificate, edge
N, E, w, col, S = rw.graph(3, 2, 32, 0.); E, w = E[w != 0], w[w != 0]; import bal; W = bal.weights(1.); w = np.array([W[N[u][0]][N[v][0]] if N[u][0] in "abc" else W[N[v][0]][N[u][0]] for u, v in E]); XY = np.array([S[i] for i in range(len(N))]); deg = np.bincount(E.ravel(), minlength=len(N)); used = deg > 0
site = lambda i: tuple(map(int, S[int(i)])); cert = certificate([site(i) for i in np.flatnonzero(used)], {edge(site(u), site(v)) for u, v in E})
role = np.array([n[0] for n in N]); C = dict(s="#1769C2", t="#2A9D5B", a="#E5A019", b="#C62F45", c="#8A5CC2", y="#111111", r="#BBBBBB"); L = dict(s="s: perkataan 1 (field dilatih)", t="t: perkataan 2 (field dilatih)", a="a: pembantu", b="b: pembantu", c="c: pembantu", y="y: hub (dibaca)", r="r: bekas rantai, tidak bersambung")
plt.rcParams["font.family"] = "Segoe UI"; fig, ax = plt.subplots(1, 2, figsize=(22, 9), width_ratios=(2.6, 1), layout="constrained"); mid = [i for i in range(len(N)) if (N[i][0] == "y" and N[i] == "y0") or (N[i][0] in "stabc" and int(N[i][1:]) < 3)]
for q, sel in ((ax[0], range(len(N))), (ax[1], mid)):
    k = set(sel); z = q is ax[1]
    for (u, v), j in zip(E, w):
        if u in k and v in k: q.plot(*XY[[u, v]].T, color="#1769C2" if j > 0 else "#C62F45", lw=2.2 if z else .8, zorder=1)
    for r in "stabcyr":
        i = [n for n in k if role[n] == r]
        if i: q.scatter(*XY[i].T, s=420 if z else 20, c=C[r], edgecolors="black", linewidths=.4, zorder=2, label=f"{L[r]} ({(role == r).sum()})")
    if z: [q.annotate(N[i], XY[i], color="white", ha="center", va="center", fontsize=10, zorder=3) for i in k]
    q.set_aspect("equal"); q.set(xlabel="x (tapak)", ylabel="y (tapak)")
ax[0].legend(loc="upper left", fontsize=10); ax[0].set_title("Seluruh graf: 32 wheel berasingan"); ax[1].set_title("Zum satu wheel W3 (× 32)")
d = deg[used]; fig.suptitle(f"Gate seimbang J = 1, sebelum latihan: {len(N)} spin ({int(used.sum())} bersambung), {len(E)} edge, degree {d.min()}/{d.mean():.2f}/{d.max()}. Biru J > 0, merah J < 0; semua J tetap.\nSusunan Z1 PASS ({cert['spans'][0]} × {cert['spans'][1]} tapak); ideal Z1 grid, not a chip run. Jadual carian berada di CPU, bukan dalam graf", fontsize=14); fig.savefig(H / "graph_before.png", dpi=70)
json.dump(dict(nodes=[dict(id=i, name=N[i], role=str(role[i]), xy=list(map(int, S[i])), colour=int(col[i]), used=bool(used[i])) for i in range(len(N))], edges=[[int(u), int(v), round(float(j), 5)] for (u, v), j in zip(E, w)], certificate=cert), open(H / "graph.json", "w"), default=str); print(len(N), int(used.sum()), len(E), d.min(), round(d.mean(), 3), d.max(), {r: int((role == r).sum()) for r in "stabcyr"}, cert)
