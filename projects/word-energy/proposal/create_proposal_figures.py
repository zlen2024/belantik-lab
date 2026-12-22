"""Three vector figures for the Word2Energy research proposal. All are original schematics.

The word graphs are bipartite (two groups, couplings only between groups), so they contain no triangles.
"""
from pathlib import Path
import math
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

P = Path(__file__).resolve().parent / 'figures'
P.mkdir(exist_ok=True)
plt.rcParams.update({'font.family': 'Times New Roman', 'mathtext.fontset': 'stix',
                     'font.size': 10, 'pdf.fonttype': 42, 'ps.fonttype': 42})
INK, GREY, GREY_BG = '#1f2328', '#8a939d', '#f1f2f4'
BLUE, BLUE_BG = '#1f5f99', '#e8f0f8'
RED, RED_BG = '#b03a2e', '#fbeceb'


def setup(w, h):
    """Axes in inches, so circles stay round and text sizes are true at \\linewidth."""
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis('off')
    return fig, ax


def box(ax, x, y, w, h, fc='white', ec=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=0.07',
                                fc=fc, ec=ec, lw=.9))


def text(ax, x, y, s, size=9.5, color=INK, **kw):
    kw.setdefault('ha', 'center')
    kw.setdefault('va', 'center')
    ax.text(x, y, s, fontsize=size, color=color, **kw)


def arrow(ax, a, b, color=INK):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=11, lw=1.0, color=color,
                                 shrinkA=0, shrinkB=0))


def node(ax, x, y, r=.055, fc='white', ec=INK):
    ax.add_patch(Circle((x, y), r, fc=fc, ec=ec, lw=.9, zorder=3))


# one shared sparse graph: 4 + 4 spins, two couplings per spin
EDGES = [(i, j) for i in range(4) for j in (i, (i + 1) % 4)]
SHADE_A = ['#1f5f99', 'white', '#9dbbd8', '#1f5f99', 'white', '#9dbbd8', '#1f5f99', 'white']
SHADE_B = ['#9dbbd8', '#1f5f99', 'white', '#1f5f99', '#9dbbd8', 'white', '#1f5f99', '#9dbbd8']


def word_graph(ax, cx, cy, dx, dy, shades, r=.055, ec=BLUE):
    left = [(cx - dx, cy + (1.5 - i) * dy) for i in range(4)]
    right = [(cx + dx, cy + (1.5 - i) * dy) for i in range(4)]
    for i, j in EDGES:
        ax.plot([left[i][0], right[j][0]], [left[i][1], right[j][1]], color=ec, lw=.8, zorder=1)
    for k, (x, y) in enumerate(left + right):
        node(ax, x, y, r=r, fc=shades[k], ec=ec)


def save(fig, name):
    fig.savefig(P / (name + '.pdf'))
    fig.savefig(P / (name + '.png'), dpi=220)
    plt.close(fig)


# 1. Where the coupling limit matters -------------------------------------------------------
fig, ax = setup(6.3, 2.85)
for x0, fc, ec in [(.03, RED_BG, RED), (2.14, GREY_BG, INK), (4.25, RED_BG, RED)]:
    box(ax, x0, .05, 2.02, 2.75, fc=fc, ec=ec)

text(ax, 1.04, 2.60, '(a) Dense layer', 10.5, RED, fontweight='bold')
left = [(.50, .86 + i * .22) for i in range(7)]
right = [(1.58, .86 + i * .22) for i in range(7)]
for i, a in enumerate(left):
    for j, b in enumerate(right):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=RED if j == 3 else GREY,
                lw=.8 if j == 3 else .35, zorder=2 if j == 3 else 1)
for x, y in left:
    node(ax, x, y)
for j, (x, y) in enumerate(right):
    node(ax, x, y, fc=RED if j == 3 else 'white', ec=RED if j == 3 else INK)
text(ax, 1.04, .52, 'each output reads all $d$ inputs')
text(ax, 1.04, .28, '$d = 300$: 300 couplings', 9.5, RED, fontweight='bold')

text(ax, 3.15, 2.60, '(b) One Z1 p-bit', 10.5, INK, fontweight='bold')
cx, cy = 3.15, 1.52
for k in range(16):
    a = 2 * math.pi * k / 16
    x, y = cx + .70 * math.cos(a), cy + .70 * math.sin(a)
    ax.plot([cx, x], [cy, y], color=INK, lw=.8, zorder=1)
    node(ax, x, y)
node(ax, cx, cy, r=.10, fc=INK)
text(ax, 3.15, .52, 'couples directly to')
text(ax, 3.15, .28, 'at most 16 others', 9.5, fontweight='bold')

text(ax, 5.26, 2.60, '(c) The mismatch', 10.5, RED, fontweight='bold')
ox, oy = 5.78, 1.52
for i in range(15):
    y = .80 + i * .103
    linked = i == 7  # about 1 in 19 inputs, close to 16 in 300
    ax.plot([4.75, ox], [y, oy], color=INK if linked else RED, lw=2.0 if linked else .6,
            ls='-' if linked else (0, (2, 2)), zorder=1)
    node(ax, 4.75, y, r=.035)
node(ax, ox, oy, r=.10, fc=INK)
text(ax, 4.45, 1.52, '300\ninputs', 9, linespacing=1.2)
text(ax, 5.26, .52, '16 can be coupled (solid)')
text(ax, 5.26, .28, '284 cannot (dashed)', 9.5, RED, fontweight='bold')
save(fig, 'problem_sparse')


# 2. Comparing two words: what the chip does and what the host does --------------------------
fig, ax = setup(6.3, 2.95)
for x, s in [(.45, 'Word'), (1.60, 'Parameters on a\nshared graph'), (3.00, 'Sampling'),
             (4.35, 'Overlap\nestimate'), (5.68, 'Ranking')]:
    text(ax, x, 2.67, s, 10, fontweight='bold', linespacing=1.15)

for name, y, shades in [('A', 1.80, SHADE_A), ('B', .72, SHADE_B)]:
    box(ax, .08, y - .22, .74, .44, fc=GREY_BG)
    text(ax, .45, y, f'word {name}', 10)
    box(ax, 1.03, y - .46, 1.14, .92, fc=GREY_BG)
    word_graph(ax, 1.45, y, .24, .21, shades, r=.05, ec=INK)
    text(ax, 1.96, y, rf'$\mathbf{{h}}_{name}$' + '\n' + rf'$\mathbf{{J}}_{name}$', 9.5)
    box(ax, 2.40, y - .46, 1.20, .92, fc=BLUE_BG, ec=BLUE)
    text(ax, 3.00, y + .25, rf'samples from $p_{name}$', 9, BLUE)
    for r in range(3):
        for c in range(6):
            up = (r * 5 + c * 3 + (name == 'B') * c * r) % 7 < 4
            node(ax, 2.63 + c * .15, y + .02 - r * .15, r=.048, fc=BLUE if up else 'white', ec=BLUE)
    arrow(ax, (.84, y), (1.01, y))
    arrow(ax, (2.19, y), (2.38, y))

box(ax, 3.83, .82, 1.04, .88, fc=GREY_BG)
text(ax, 4.35, 1.40, 'energy of each\nsample under\nA and B', 9, linespacing=1.2)
text(ax, 4.35, .99, r'$\widehat{\mathrm{BC}}(A,B)$', 10)
box(ax, 5.10, .82, 1.15, .88, fc=GREY_BG)
text(ax, 5.68, 1.54, 'for word A:', 9)
for k in range(3):
    text(ax, 5.68, 1.34 - .18 * k, f'{k + 1}.  candidate {k + 1}', 9)
arrow(ax, (3.62, 1.80), (3.82, 1.45))
arrow(ax, (3.62, .72), (3.82, 1.07))
arrow(ax, (4.89, 1.26), (5.08, 1.26))

for x, fc, ec, s in [(.95, BLUE_BG, BLUE, 'sampled on the chip (THRML in this study)'),
                     (4.10, GREY_BG, INK, 'computed on the host')]:
    ax.add_patch(Rectangle((x, .03), .16, .12, fc=fc, ec=ec, lw=.9))
    text(ax, x + .23, .09, s, 9, ha='left')
save(fig, 'word2energy_pipeline')


# 3. Provisional timeline -------------------------------------------------------------------
fig, ax = setup(6.3, 2.55)
x0, mw = 2.72, .188  # start of month 1 and width of one month
tasks = [('WP1  Literature search and protocol', 1, 4),
         ('WP2  Formulation and placement (RQ1)', 3, 7),
         ('WP3  Coupling-limit experiments (RQ2)', 6, 13),
         ('WP4  THRML sampling study (RQ3)', 10, 15),
         ('WP5  Thesis writing', 11, 18)]

for m in range(19):
    x = x0 + m * mw
    ax.plot([x, x], [.32, 2.20], color='#d8dbde', lw=.5, zorder=0)
for m in [1, 3, 6, 9, 12, 15, 18]:
    text(ax, x0 + (m - .5) * mw, 2.32, str(m), 9)
text(ax, x0 - .12, 2.32, 'Month', 9.5, ha='right', fontweight='bold')
for k, (name, a, b) in enumerate(tasks):
    y = 2.01 - k * .36
    text(ax, .06, y, name, 9.5, ha='left')
    ax.add_patch(Rectangle((x0 + (a - 1) * mw, y - .10), (b - a + 1) * mw, .20, fc=BLUE, ec='none', zorder=2))
for month, lab in [(4, 'M1'), (13, 'M2'), (15, 'M3'), (18, 'M4')]:
    x = x0 + month * mw
    ax.plot([x], [.26], marker='D', ms=6, color=RED)
    text(ax, x, .09, lab, 9, RED)
save(fig, 'timeline')
