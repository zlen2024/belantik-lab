"""D = 24 graph on the Z1 chessboard: every site of the bounding box, unused ones included. Placement is re-certified before drawing."""
import json, sys
from pathlib import Path
import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H.parents[2] / "scripts")); from w2e_z1_layout import certificate, edge
g = json.loads((H / "graph.json").read_text()); P = {n["name"]: tuple(n["xy"]) for n in g["nodes"]}; E = g["edges"]; cert = certificate(list(P.values()), {edge(P[e["u"]], P[e["v"]]) for e in E}); assert (cert["sites"], cert["edges"], cert["max_used_degree"], cert["spans"]) == (135, 206, 8, [50, 30]), cert
COL = dict(s="#1769C2", t="#D9600B", a="#8A94A6", b="#8A94A6", c="#8A94A6", y="#7440C9", r="#0F7F5A"); X = np.array(list(P.values())); (x0, y0), (x1, y1) = X.min(0), X.max(0); sub = lambda n: n[0] + n[1:].split("_")[0].translate(str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉"))
def board(ax, xa, xb, ya, yb, fs, lw):
    for x in range(xa, xb + 1):
        for y in range(ya, yb + 1): ax.add_patch(Rectangle((x - .5, y - .5), 1, 1, fc="#E3E7EE" if (x + y) % 2 else "#FFFFFF", ec="#D3D9E3", lw=.3, zorder=0))
    ins = lambda p: xa <= p[0] <= xb and ya <= p[1] <= yb
    for e in E:
        u, v = P[e["u"]], P[e["v"]]
        if ins(u) and ins(v): ch = {e["u"][0], e["v"][0]} == {"y", "r"}; ax.plot(*zip(u, v), color="#0F7F5A" if ch else "#3B4660" if e["J"] > 0 else "#C62F45", lw=lw * (2.6 if ch else 1), zorder=1, solid_capstyle="round")
    for n, p in P.items():
        if ins(p): ax.add_patch(Rectangle((p[0] - .42, p[1] - .42), .84, .84, fc=COL[n[0]], ec="black", lw=.4, zorder=2)); ax.text(*p, sub(n), ha="center", va="center", color="white", fontsize=fs, zorder=3, fontweight="bold")
    ax.set(xlim=(xa - .6, xb + .6), ylim=(ya - .6, yb + .6), aspect="equal"); ax.tick_params(labelsize=7); ax.set_xlabel("x (tapak)", fontsize=9); ax.set_ylabel("y (tapak)", fontsize=9)
plt.rcParams["font.family"] = "Segoe UI"; fig, ax = plt.subplots(figsize=(24, 15.6)); board(ax, x0, x1, y0, y1, 8.5, 1.1)
for k, l in (("s", "s: perkataan tengah (24)"), ("t", "t: konteks (24)"), ("a", "a, b, c: pembantu (72)"), ("y", "y: hub, sebenar atau rawak (8)"), ("r", "r: relay rantai (7)")): ax.scatter([], [], marker="s", s=110, c=COL[k], label=l)
ax.plot([], [], color="#3B4660", label="J > 0"); ax.plot([], [], color="#C62F45", label="J < 0"); ax.plot([], [], color="#0F7F5A", lw=4, label="rantai hub"); ax.legend(loc="lower right", fontsize=11, framealpha=1)
ax.set_title(f"D = 24 atas papan catur Z1: 135 p-bit, 206 sambungan, {50 * 30 - 135} tapak kosong dalam kotak 50 × 30. Jiran paling banyak 8 (had 16)\nPetak putih dan kelabu = dua warna kemas kini. Sijil susunan lulus. Ideal Z1 grid, not a chip run", fontsize=15); fig.tight_layout(); fig.savefig(H / "graph_board.png", dpi=85); plt.close(fig)
w = [P[n] for n in P if (n[0] in "stabc" and int(n[1:]) < 3) or n in ("y0", "r0_0", "y1")]; (a0, b0), (a1, b1) = np.min(w, 0), np.max(w, 0); fig, ax = plt.subplots(figsize=(11, 13)); keep = {n for n in P if P[n] in w}; E = [e for e in E if e["u"] in keep and e["v"] in keep]; P = {n: P[n] for n in keep}; board(ax, a0, a1, b0, b1, 15, 2)
ax.set_title("Zoom: wheel pertama (3 dimensi) dan sambungan ke hub y₁.\nCorak ini berulang 8 kali; spin wheel lain tidak dilukis. Ideal Z1 grid, not a chip run", fontsize=12); fig.tight_layout(); fig.savefig(H / "graph_board_zoom.png", dpi=80)
used = X.sum(1) % 2; print(cert["spans"], "colour split", int((used == 0).sum()), int(used.sum()), "wheel spins", len(keep))
