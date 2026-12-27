"""One wheel without the chip: left the idea after the helpers are summed out, right the exact 16 spins and 24 couplings read from graph.json."""
import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; from pathlib import Path
H = Path(__file__).resolve().parent; G = json.loads((H.parent / "hf_release/word2energy/graph.json").read_text())
L = dict(a=(1, -.75), b=(1, .75), s=(2.1, -.75), t=(2.1, .75), c=(3, 0)); C = dict(y="#f2a600", s="#257de0", t="#00b894", a="#dddddd", b="#dddddd", c="#dddddd")
def at(n, idea=False):
    if n == "y0": return np.zeros(2)
    r, l = L[n[0]]; q = np.deg2rad(90 + 120 * int(n[1:])); u = np.array([np.cos(q), np.sin(q)]); v = np.array([u[1], -u[0]]); return r * u + l * v
E = [(e["u"], e["v"], e["J"]) for e in G["edges"]]; m = ["y0"] + [c + str(i) for i in range(3) for c in "stabc"]; E = [e for e in E if e[0] in m and e[1] in m]; assert len(E) == 24
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 15}); fig, ax = plt.subplots(1, 2, figsize=(15, 8.2), layout="constrained")
def dots(x, names):
    for n in names: p = at(n); x.scatter(*p, s=1500 if n == "y0" else 900, c=C[n[0]], edgecolors="#191919", linewidths=1.3, zorder=3); x.text(*p, "y" if n == "y0" else n, ha="center", va="center", weight="bold", color="white" if n[0] in "s" else "#191919", zorder=4)
x = ax[0]
for i in range(3): s, t = at(f"s{i}"), at(f"t{i}"); x.plot(*zip(s, t), color="#191919", lw=5); x.plot(*zip((0, 0), (s + t) / 2), color="#f2a600", lw=2.5, ls=(0, (3, 2)))
dots(x, ["y0"] + [c + str(i) for i in range(3) for c in "st"]); x.set_title("1. Idea: y ialah suis untuk tiga sambungan s–t\ny = +1: sambungan hidup (J = 1).  y = −1: mati (0)")
x = ax[1]
for u, v, J in E: x.plot(*zip(at(u), at(v)), color="#666666", lw=1 + 2.6 * abs(J), ls="-" if J > 0 else (0, (3, 1.6)), zorder=1)
dots(x, m); x.set_title("2. Spin sebenar: tiga heksagon berkongsi satu hub y\n16 spin, 24 coupling")
for x in ax: x.set_aspect("equal"); x.axis("off"); x.set_xlim(-3.5, 3.5); x.set_ylim(-2.7, 3.5)
fig.legend(handles=[plt.Line2D([], [], marker="o", ls="", ms=13, mfc=C[k], mec="#191919", label=l) for k, l in (("y", "y: hub"), ("s", "s: perkataan"), ("t", "t: konteks"), ("a", "a, b, c: pembantu"))] + [plt.Line2D([], [], color="#666666", lw=3, label="mahu sama"), plt.Line2D([], [], color="#666666", lw=3, ls=(0, (3, 1.6)), label="mahu berlawanan")], loc="outside lower center", ncols=6, frameon=False)
fig.savefig(H / "wheel_simple.png", dpi=85)
