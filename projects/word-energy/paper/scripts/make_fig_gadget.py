"""Schematic figure: one cue of the IB2 star graph (K7) and its auxiliary-spin gadget.

Pure illustration (no data). Run from projects/word-energy:
    .venv/Scripts/python -I paper/scripts/make_fig_gadget.py
Writes paper/figures/star_gadget.pdf.
"""
import itertools
import pathlib

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parents[2] / 'paper' / 'figures' / 'star_gadget.pdf'
plt.rcParams.update({'font.size': 9, 'font.family': 'serif'})

ang = np.pi / 2 + np.arange(6) * 2 * np.pi / 6
leaf = np.c_[np.cos(ang), np.sin(ang)]
h = np.array([0.0, 0.0])
H_COL, L_COL, A_COL = '#d6604d', '#4393c3', '#bababa'

fig, ax = plt.subplots(1, 2, figsize=(6.4, 3.0), constrained_layout=True)

# (a) original: h -- 6 leaves (kappa) and 15 leaf-leaf couplings W_c -> K7
a = ax[0]
for i, j in itertools.combinations(range(6), 2):
    a.plot(*zip(leaf[i], leaf[j]), color='#4393c3', lw=0.7, alpha=0.6, zorder=1)
for i in range(6):
    a.plot(*zip(h, leaf[i]), color='#d6604d', lw=1.4, zorder=1)
a.scatter(*leaf.T, s=170, color=L_COL, edgecolor='k', zorder=3)
a.scatter(*h, s=230, color=H_COL, edgecolor='k', zorder=3)
a.text(0, 0, '$h$', ha='center', va='center', zorder=4)
for i in range(6):
    a.text(*(leaf[i] * 1.0), f'$u_{i + 1}$', ha='center', va='center', fontsize=7, zorder=4)
a.set_title('(a) one cue of the star graph: $K_7$\n(red: $\\kappa_{w,i}$; blue: $W_{c,ii\'}$)', fontsize=9)

# (b) gadget: each leaf-leaf edge replaced by an auxiliary spin t_{ii'}
b = ax[1]
for i in range(6):
    b.plot(*zip(h, leaf[i]), color='#d6604d', lw=1.4, zorder=1)
pairs = list(itertools.combinations(range(6), 2))
aux = []
for k, (i, j) in enumerate(pairs):
    mid = (leaf[i] + leaf[j]) / 2
    # push auxiliary sites outward so edges stay readable
    r = np.linalg.norm(mid)
    if r > 1e-6:
        p = mid / r * (1.35 + 0.13 * (k % 5))
    else:  # opposite leaves: put the auxiliary site off-axis, perpendicular to the pair
        d = leaf[j] - leaf[i]
        perp = np.array([-d[1], d[0]]) / np.linalg.norm(d)
        p = perp * 1.85
    aux.append(p)
    b.plot(*zip(leaf[i], p), color='#878787', lw=0.6, zorder=1)
    b.plot(*zip(leaf[j], p), color='#878787', lw=0.6, zorder=1)
aux = np.array(aux)
b.scatter(*aux.T, s=40, color=A_COL, edgecolor='k', lw=0.5, zorder=3)
b.scatter(*leaf.T, s=170, color=L_COL, edgecolor='k', zorder=3)
b.scatter(*h, s=230, color=H_COL, edgecolor='k', zorder=3)
b.text(0, 0, '$h$', ha='center', va='center', zorder=4)
b.set_title('(b) gadget: 15 auxiliary spins $t$ (grey)\ncouplings $a$, $\\mathrm{sign}(J)\\,a$; bipartite', fontsize=9)

for a_ in ax:
    a_.set_aspect('equal')
    a_.axis('off')
ax[0].set_xlim(-1.3, 1.3)
ax[0].set_ylim(-1.3, 1.3)
ax[1].set_xlim(-2.0, 2.0)
ax[1].set_ylim(-2.0, 2.0)
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT)
print('wrote', OUT)
