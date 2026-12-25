"""Pre-training figure and graph.json for the chain-of-wheels graph (python figures.py before)."""
import json
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rw, graphs as G
HERE = Path(__file__).resolve().parent; c, L, K = 4, 3, .5
COL = dict(s="#2b6cb0", t="#c05621", a="#a0aec0", b="#a0aec0", c="#cbd5e0", y="#276749", r="#805ad5")
ROLE = {"s": "s: dimensi perkataan tengah (field dilatih)", "t": "t: dimensi konteks (field dilatih)", "a": "pembantu a/b/c (field tetap)", "y": "y: hub wheel (field tetap f)", "r": "r: relay rantai (tiada field)"}


def draw(ax, names, E, w, pos, label=True, size=200, fs=6):
    for (u, v), x in zip(E, w):
        relay = names[u][0] in "yr" and names[v][0] in "yr"
        ax.plot(*zip(pos[u], pos[v]), color="#805ad5" if relay else ("#2f855a" if x > 0 else "#c53030"), lw=1.6 if relay else .9, zorder=1)
    for i, n in enumerate(names):
        ax.scatter(*pos[i], s=size, c=COL[n[0]], zorder=2, edgecolors="black", linewidths=1.4 if sum(pos[i]) % 2 else .3, marker="s" if n[0] == "y" else "o")
        if label:
            ax.text(*pos[i], n, ha="center", va="center", fontsize=fs, color="white" if n[0] in "styr" else "black", zorder=3)


def stats(M):
    names, E, w, colour, sites = rw.graph(c, L, M, K); deg = np.bincount(E.ravel(), minlength=len(names))
    want = {G.edge(sites[u], sites[v]) for u, v in E}; cert = G.certificate([sites[i] for i in range(len(names))], want)
    return names, E, w, sites, dict(spins=len(names), edges=len(E), deg_min=int(deg.min()), deg_mean=float(deg.mean()), deg_max=int(deg.max()), two_colour=bool((colour[E[:, 0]] != colour[E[:, 1]]).all()), box=cert["spans"], digest=cert["edge_digest"])


def before():
    fig = plt.figure(figsize=(16, 15)); gs = fig.add_gridspec(3, 2, height_ratios=[1.15, 1.5, .7])
    ax = fig.add_subplot(gs[0, 0]); ax.set_title("Satu wheel (4 dimensi), susunan logik: diulang D/4 kali", fontsize=10)
    names, E = ["y0"], []
    pos = [(0., 0.)]
    for d in range(c):
        a = np.pi / 2 * d + np.pi / 4
        for n, r, off in ((f"s{d}", 2.2, -.38), (f"t{d}", 2.2, .38), (f"a{d}", 1.25, -.22), (f"b{d}", 1.25, .22), (f"c{d}", 3.0, 0.)):
            names.append(n); pos.append((r * np.cos(a + off), r * np.sin(a + off)))
    idx = {n: i for i, n in enumerate(names)}
    W = {"a": {"s": rw.Q["al"], "t": rw.Q["al"], "y": rw.Q["ay"]}, "b": {"s": rw.Q["al"], "t": rw.Q["al"], "y": -rw.Q["ay"]}, "c": {"s": rw.Q["e"], "t": -rw.Q["e"]}}
    w = []
    for d in range(c):
        for u, v in G.gadget_edges(d, "y0"):
            E.append((idx[u], idx[v])); w.append(W[u[0]][v[0]])
    draw(ax, names, E, w, pos, size=330, fs=7); ax.set_aspect("equal"); ax.axis("off")
    ax = fig.add_subplot(gs[0, 1]); ax.axis("off"); ax.set_title("Kira-kira (semua J tetap, dikira daripada J=1, K=0.5; 0 edge dilatih)", fontsize=10)
    rows = [["D", "wheel", "spin", "edge", "degree", "dua warna", "kotak Z1"]]
    meta = {}
    for D in (8, 16, 32, 64, 256):
        nm, E_, w_, sites, s = stats(D // c); meta[D] = s
        rows.append([D, D // c, s["spins"], s["edges"], f"{s['deg_min']}/{s['deg_mean']:.2f}/{s['deg_max']}", "ya" if s["two_colour"] else "TIDAK", f"{s['box'][0]}×{s['box'][1]}"])
    t = ax.table(cellText=rows, loc="upper center", cellLoc="center"); t.auto_set_font_size(False); t.set_fontsize(9); t.scale(1, 1.6)
    txt = (f"Coupling tetap: s,t↔a,b = +{rw.Q['al']:.2f}; a↔y = {rw.Q['ay']:.3f}; b↔y = {-rw.Q['ay']:.3f}; s↔c = +{rw.Q['e']:.3f}; t↔c = {-rw.Q['e']:.3f}\n"
           f"Rantai y–r–r–y: setiap edge {np.arctanh(np.tanh(K) ** (1 / L)):.3f} (setara K = {K}). s–t tidak disambung terus.\n"
           "Dilatih: hanya field s dan t, iaitu embedding (2 × 1000 × D).\nHijau J>0, merah J<0, ungu rantai. Garis tepi nod tebal = warna kemas kini kedua.")
    ax.text(0, .28, txt, fontsize=9, transform=ax.transAxes, va="top")
    for k, (n, lab) in enumerate(ROLE.items()):
        ax.scatter([], [], c=COL[n], label=lab, marker="s" if n == "y" else "o")
    ax.legend(loc="lower left", fontsize=8, ncol=2)
    nm, E_, w_, sites, s = stats(2); ax = fig.add_subplot(gs[1, :]); draw(ax, nm, E_, w_, [sites[i] for i in range(len(nm))], size=260, fs=6.5)
    ax.scatter(*zip(*[(x, y) for x in range(min(p[0] for p in sites.values()), max(p[0] for p in sites.values()) + 1) for y in range(min(p[1] for p in sites.values()), max(p[1] for p in sites.values()) + 1)]), s=3, c="#e2e8f0", zorder=0)
    ax.set_title(f"Ideal Z1 grid, not a chip run — SEMUA {s['spins']} spin bagi D = 8 (satu pasangan perkataan); titik kelabu = site tidak digunakan", fontsize=10); ax.set_aspect("equal"); ax.set_xlabel("x"); ax.set_ylabel("y")
    nm, E_, w_, sites, s = stats(16); ax = fig.add_subplot(gs[2, :]); draw(ax, nm, E_, w_, [sites[i] for i in range(len(nm))], label=False, size=12)
    ax.set_title(f"Ideal Z1 grid — D = 64: {s['spins']} spin, {s['edges']} edge, sel yang sama diulang 16 kali (kotak {s['box'][0]}×{s['box'][1]})", fontsize=10); ax.set_aspect("equal")
    fig.tight_layout(); fig.savefig(HERE / "graph_before.png", dpi=110); plt.close(fig)
    nm, E_, w_, sites, s = stats(2)
    (HERE / "graph.json").write_text(json.dumps(dict(label="ideal Z1 grid, not a chip run", c=c, L=L, K=K, J=rw.J, nodes=[dict(name=n, role=n[0], xy=sites[i]) for i, n in enumerate(nm)],
                                                      edges=[dict(u=nm[u], v=nm[v], J=float(x), trained=False) for (u, v), x in zip(E_, w_)], D8=s, by_D=meta, periodic_cell=json.loads((HERE / "periodic_c4_L3.json").read_text())), indent=1))
    print(json.dumps(meta))


if __name__ == "__main__":
    before()
