"""Schematics for proposal_spin.tex: the training loop (host against sampler), one wheel, and the provisional timeline."""
from pathlib import Path
import math, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle
P = Path(__file__).resolve().parent / 'figures'
plt.rcParams.update({'font.family': 'Times New Roman', 'mathtext.fontset': 'stix', 'pdf.fonttype': 42})
INK, GREY, BLUE, BLUE_BG, GOLD, GOLD_BG, RED = '#1f2328', '#8a939d', '#1f5f99', '#e8f0f8', '#9a6a00', '#fbf3df', '#b03a2e'

def setup(w, h):
    fig = plt.figure(figsize=(w, h)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, w); ax.set_ylim(0, h); ax.axis('off'); return fig, ax
def text(ax, x, y, s, size=9.5, color=INK, ha='center', **k): ax.text(x, y, s, fontsize=size, color=color, ha=ha, va='center', **k)
def box(ax, x, y, w, h, ec, fc): ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=.06', ec=ec, fc=fc, lw=1.1))
def arrow(ax, a, b, color=INK): ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=11, lw=1.2, color=color, shrinkA=0, shrinkB=0))

# 1. Training loop
fig, ax = setup(6.3, 2.75)
box(ax, .05, .1, 2.45, 2.55, GREY, '#f1f2f4'); box(ax, 3.8, .1, 2.45, 2.55, GOLD, GOLD_BG)
text(ax, 1.275, 2.47, 'Host computer', 11, fontweight='bold'); text(ax, 5.025, 2.47, 'Spin sampler (THRML)', 11, GOLD, fontweight='bold')
for y, s in [(1.95, 'Choose a word pair,\nreal or random'), (1.25, 'Look up the fields\nof both words'), (.5, 'Count spins and add the\nresult to the table')]:
    box(ax, .2, y - .25, 2.15, .5, GREY, 'white'); text(ax, 1.275, y, s)
arrow(ax, (1.275, 1.70), (1.275, 1.50))
for y, s in [(1.6, 'Free run: hubs fluctuate\n(is the pair real?)'), (.75, 'Clamped runs: hubs held\nat $+1$ and at $-1$')]:
    box(ax, 3.95, y - .28, 2.15, .56, GOLD, 'white'); text(ax, 5.025, y, s)
arrow(ax, (2.35, 1.35), (3.8, 1.6), BLUE); text(ax, 3.15, 1.76, 'fields', 9.5, BLUE)
arrow(ax, (3.8, .72), (2.35, .5), BLUE); text(ax, 3.15, .4, 'spin samples', 9.5, BLUE)
for e in ('pdf', 'png'): fig.savefig(P / f'proposal_loop.{e}', dpi=220)

# 2. One wheel, before and after the triangle is removed. Edges are those of the pairwise gadget.
fig, ax = setup(6.3, 2.6)
def node(p, s, c, r=.17): ax.add_patch(Circle(p, r, fc=c, ec=INK, lw=1, zorder=3)); text(ax, *p, s, 10, 'white' if c != 'white' else INK, zorder=4)
def edge(p, q, c=INK, ls='-'): ax.plot(*zip(p, q), color=c, lw=1.4, ls=ls, zorder=1)
text(ax, 1.3, 2.45, '(a) Gated term, one dimension', 10.5, fontweight='bold'); text(ax, 4.45, 2.45, '(b) Pairwise replacement', 10.5, fontweight='bold')
y, s, t = (1.3, 1.95), (.6, .85), (2.0, .85)
ax.fill(*zip(y, s, t), color='#fbeceb', zorder=0)
for p, q in ((y, s), (y, t), (s, t)): edge(p, q, RED, '--')
node(y, '$y$', RED); node(s, '$s$', BLUE); node(t, '$t$', BLUE); text(ax, 1.3, 1.2, '$y\\,s\\,t$', 11, RED)
text(ax, 1.3, .25, 'three spins at once: not a coupling', 9.5)
Y, A, B, C, S, T = (4.45, 2.1), (3.6, 1.68), (5.3, 1.68), (4.45, .66), (3.6, 1.0), (5.3, 1.0)
for p, q in ((Y, A), (Y, B), (A, S), (A, T), (B, S), (B, T), (C, S), (C, T)): edge(p, q)
node(Y, '$y$', RED); node(S, '$s$', BLUE); node(T, '$t$', BLUE)
for p, n in ((A, '$a$'), (B, "$b'$"), (C, '$c$')): node(p, n, 'white')
text(ax, 4.45, .25, 'pairs only, two groups, no triangle', 9.5)
G = {'y': 0, 's': 0, 't': 0, 'a': 1, 'b': 1, 'c': 1}
assert all(G[u] != G[v] for u, v in ('ya', 'yb', 'as', 'at', 'bs', 'bt', 'cs', 'ct'))
for e in ('pdf', 'png'): fig.savefig(P / f'proposal_wheel.{e}', dpi=220)

# 3. Timeline
fig, ax = setup(6.3, 2.55); x0, mw = 2.85, .182
tasks = [('WP1  Literature search and protocol', 1, 4), ('WP2  Formulation and placement (RQ1)', 3, 7), ('WP3  Training from samples (RQ2)', 6, 13),
         ('WP4  Sampling cost and growth (RQ3)', 10, 15), ('WP5  Thesis writing', 11, 18)]
for m in range(19): ax.plot([x0 + m * mw] * 2, [.32, 2.2], color='#d8dbde', lw=.5, zorder=0)
for m in (1, 3, 6, 9, 12, 15, 18): text(ax, x0 + (m - .5) * mw, 2.32, str(m), 9)
text(ax, x0 - .12, 2.32, 'Month', 9.5, ha='right', fontweight='bold')
for k, (n, a, b) in enumerate(tasks):
    yy = 2.01 - k * .36; text(ax, .06, yy, n, 9.5, ha='left'); ax.add_patch(Rectangle((x0 + (a - 1) * mw, yy - .1), (b - a + 1) * mw, .2, fc=BLUE, ec='none', zorder=2))
for m, l in ((4, 'M1'), (13, 'M2'), (15, 'M3'), (18, 'M4')): ax.plot([x0 + m * mw], [.26], marker='D', ms=6, color=RED); text(ax, x0 + m * mw, .09, l, 9, RED)
for e in ('pdf', 'png'): fig.savefig(P / f'proposal_timeline.{e}', dpi=220)
