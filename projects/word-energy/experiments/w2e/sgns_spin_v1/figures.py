"""Graph figures drawn from PairGraph's real edge list.  python figures.py before | after"""
import json, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
from matplotlib.lines import Line2D
import spin_sgns as M
from train import HERE, D
ROLE = {"match": ("#7b3fb5", "y: spin padanan (1)"), "centre": ("#2a78c2", "s: perkataan tengah (8)"), "context": ("#1b9a77", "t: perkataan konteks (8)"), "aux": ("#d9a514", "a: spin pembantu (24)")}


def pos(i, name):
    if name == "y": return (D - 1) / 2, 3.1
    k = int(name.split("_")[1]) if "_" in name else int(name[1:]); key = name.split("_")[0] if "_" in name else name[0]
    return {"a1": (k - .24, 1.9), "a2": (k + .24, 1.9), "s": (k - .24, .95), "t": (k + .24, .95), "a3": (k, .2)}[key]


def edgestyle(w, vmax):
    return dict(color="#c0392b" if w < 0 else "#2c5d8f", lw=.6 + 2.6 * abs(w) / vmax, alpha=.75)


def draw(ax, G, field=None, dims=range(D), label=False):
    vm = max(map(abs, G.weights)) or 1; P = [pos(i, n) for i, n in enumerate(G.names)]
    keep = [n == "y" or int(n.split("_")[-1] if "_" in n else n[1:]) in dims for n in G.names]
    for (u, v), w in zip(G.edges, G.weights):
        if keep[u] and keep[v]:
            a, b = P[u], (P[v] if not label or G.names[v] != "y" else (0, 2.9)); ax.plot(*zip(a, b), zorder=1, **edgestyle(w, vm))
            if label: ax.text(a[0] * .62 + b[0] * .38, a[1] * .62 + b[1] * .38, f"{w:+.2f}", fontsize=8, ha="center", va="center", bbox=dict(fc="white", ec="none", pad=.6), zorder=2)
    fm = None if field is None else max(1.5, abs(field[1:1 + 2 * D]).max()); sc = None
    for i, n in enumerate(G.names):
        if not keep[i]: continue
        x, y = P[i] if not label or n != "y" else (0, 2.9); s = {"match": 420}.get(G.roles[i], 150) * (2.2 if label else 1)
        c = dict(color=ROLE[G.roles[i]][0]) if field is None else dict(c=[np.clip(field[i], -fm, fm)], cmap="PuOr", vmin=-fm, vmax=fm)
        sc = ax.scatter([x], [y], s=s, edgecolors=ROLE[G.roles[i]][0] if field is not None else "white", linewidths=1.6, zorder=3, **c)
        dark = field is None or abs(field[i]) > .6 * fm
        ax.text(x, y, n if n == "y" else n.split("_")[0] if label else n[0] if n[0] in "st" else n[1], ha="center", va="center", fontsize=8 if label else 7, color="white" if dark else "black", zorder=4)
    ax.axis("off"); return sc


def before():
    G = M.PairGraph(D, .5); dg = G.degrees(); fig = plt.figure(figsize=(15, 11)); g = fig.add_gridspec(2, 2, height_ratios=[1, 1.05], width_ratios=[1, 1.35], hspace=.24, wspace=.06)
    ax = fig.add_subplot(g[0, :]); draw(ax, G)
    for i in range(D): ax.text(i, -.12, f"dimensi {i}", ha="center", fontsize=9)
    ax.set_title(f"A. Graf penuh bagi satu pasangan perkataan: {G.n} spin, {len(G.edges)} edge, degree min {dg.min()} / purata {dg.mean():.2f} / maks {dg.max()} (y), dua warna\nBelum disusun pada Z1. Simulator THRML, bukan chip.", fontsize=12, loc="left")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=c, label=l, ms=9) for c, l in ROLE.values()] + [Line2D([], [], color="#2c5d8f", lw=2, label="coupling positif, tetap"), Line2D([], [], color="#c0392b", lw=2, label="coupling negatif, tetap")], loc="upper left", fontsize=9, frameon=False)
    ax = fig.add_subplot(g[1, 0]); draw(ax, G, dims=[0], label=True); ax.set_xlim(-.62, .62); ax.set_ylim(-.05, 3.3)
    ax.set_title("B. Zoom satu dimensi (× 8, y dikongsi): 8 edge\nKesan bersih: coupling s-t = 0.5 bila y=+1, dan 0 bila y=−1", fontsize=11, loc="left")
    ax = fig.add_subplot(g[1, 1]); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 6)
    ax.set_title("C. Lawan dan kawalan", fontsize=11, loc="left")
    def box(x, y, w, h, t, c): ax.add_patch(plt.Rectangle((x, y), w, h, fc=c, ec="#444", lw=1)); ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=8.5)
    def arr(a, b): ax.annotate("", b, a, arrowprops=dict(arrowstyle="->", color="#444"))
    box(0, 4.35, 3.1, 1.2, "Lapisan 1a: jadual tengah U\nid → 8 nombor\n8,000 param, 0.032 MB, dilatih", "#d6e6f5"); box(0, 2.75, 3.1, 1.2, "Lapisan 1b: jadual konteks V\nid → 8 nombor\n8,000 param, 0.032 MB, dilatih", "#d3efe6")
    box(4.1, 3.55, 2.4, 1.2, "Lapisan 2: dot product\n(8),(8) → 1\n0 param", "#eee"); box(7.5, 3.55, 2.3, 1.2, "Lapisan 3: sigmoid\n1 → P(sebenar)\n0 param", "#eee")
    arr((3.1, 4.95), (4.1, 4.4)); arr((3.1, 3.35), (4.1, 3.9)); arr((6.5, 4.15), (7.5, 4.15))
    ax.text(0, 5.72, "Word2Vec biasa (neural network, tiada bias, dropout, norm atau skip): 16,000 param, 0.064 MB", fontsize=9, weight="bold")
    ax.text(0, 1.75, "Kawalan coupling dimatikan: graf A,\nJ = 0, 0 edge aktif (41 spin bebas)", fontsize=9, weight="bold")
    ax.text(0, .95, "Kawalan rawak: nilai permulaan\nyang sama, tidak dilatih", fontsize=9, weight="bold")
    for i in range(D):       # node-level zoom of layer 1a: one word id switches on one row of U
        ax.plot([6.0, 7.6], [1.55, 2.75 - .33 * i], color="#2a78c2", lw=1, zorder=1); ax.scatter([7.6], [2.75 - .33 * i], s=70, color="#2a78c2", zorder=2); ax.text(7.8, 2.75 - .33 * i, f"u[{i}]", fontsize=8, va="center")
    ax.scatter([6.0], [1.55], s=170, color="#7a8794", zorder=2); ax.text(5.8, 1.55, "id\nperkataan", fontsize=8, ha="right", va="center"); ax.text(8.4, 1.55, "Zoom lapisan 1a:\n1 id → 8 nod,\n8 berat (satu baris U)", fontsize=8.5, va="center")
    ax.text(0, -.35, "Model spin: dilatih = field h (spin s) dan g (spin t), 1,000 perkataan × 8 × 2 = 16,000 param, 0.064 MB.\nSemua 64 coupling, field spin pembantu dan field y adalah tetap dan sama bagi semua pasangan.", fontsize=9)
    fig.savefig(HERE / "graph_before.png", dpi=130, bbox_inches="tight")
    (HERE / "graph.json").write_text(json.dumps(dict(nodes=[dict(name=n, role=r, degree=int(d), colour=int(r == "aux")) for n, r, d in zip(G.names, G.roles, dg)], edges=[dict(u=G.names[u], v=G.names[v], J=float(w), type=k, trained=False) for (u, v), w, k in zip(G.edges, G.weights, G.edge_types)], constants={k: float(v) for k, v in G.q.items()}, z1_coordinates=None, note="not placed on Z1 yet"), indent=1))


def after():
    from data import OUT
    z = np.load(OUT); words = list(z["words"]); e = np.load(HERE / "runs" / "step1.npz")["exact"][0]; w, c = "film", "music"; hw, gc = e[0][words.index(w)], e[1][words.index(c)]
    G = M.PairGraph(D, .5); f = np.asarray(G.fields(hw, gc)); sc = float(M.score(hw, gc, .5)); mn = min(map(abs, G.weights))
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(15, 9.6), gridspec_kw=dict(height_ratios=[1.35, 1], hspace=.22)); m = draw(ax, G, f)
    for i in range(D): ax.text(i, -.12, f"dimensi {i}", ha="center", fontsize=9)
    fig.colorbar(m, ax=ax, shrink=.7, pad=.01, label="field spin (oren negatif, ungu positif)")
    ax.set_title(f"A. Selepas latihan Langkah 1 (gradient tepat, seed 0): pasangan '{w}' - '{c}', skor {sc:+.2f}, P(y=+1) = {1 / (1 + np.exp(-sc)):.2f}\n"
                 f"64 coupling tetap, tidak dilatih: |J| {mn:.2f} hingga {max(map(abs, G.weights)):.2f}; 0 coupling hampir sifar (ambang .05). Belum disusun pada Z1.", fontsize=12, loc="left")
    ax.legend(handles=[Line2D([], [], color="#2c5d8f", lw=2, label="J positif"), Line2D([], [], color="#c0392b", lw=2, label="J negatif")], loc="upper left", frameon=False)
    b = np.linspace(-5, 5, 81); bx.hist(e[0].ravel(), b, histtype="step", lw=2, color=ROLE["centre"][0], label="h, perkataan tengah (8,000)"); bx.hist(e[1].ravel(), b, histtype="step", lw=2, color=ROLE["context"][0], label="g, perkataan konteks (8,000)")
    for x in (-1.472, 1.472): bx.axvline(x, color="#999", ls="--", lw=1)
    bx.set_title(f"B. Semua 16,000 field yang dilatih. Di luar garis putus, |tanh| > .9: spin hampir beku ({(abs(np.tanh(e)) > .9).mean():.1%})", fontsize=12, loc="left"); bx.set_xlabel("nilai field"); bx.set_ylabel("bilangan"); bx.legend(frameon=False); bx.spines[["top", "right"]].set_visible(False)
    fig.savefig(HERE / "graph_after.png", dpi=130, bbox_inches="tight")


if __name__ == "__main__":
    {"before": before, "after": after}[sys.argv[1]]()
