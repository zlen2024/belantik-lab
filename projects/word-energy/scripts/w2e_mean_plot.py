"""Draft: mean of the nine similarity benchmarks (100 x Spearman) against stored inference payload."""
import csv, json, sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'experiments/w2e/mean_plot'
load = lambda p: json.loads((ROOT / p).read_text())
old = load('experiments/w2e/v4_e1b/old_benchmarks.json')
new = load('experiments/w2e/v5_gnews/result.json')['scores']
names = [r['benchmark'] for r in old]
assert len(names) == 9
paper = {r['benchmark']: r for r in load('experiments/gaussian_benchmark/results.json')['results']}
scores = {
    'v4 default': [new[n]['v5r'] for n in names],
    'v4 base': [r['v4'] for r in old],
    'v3': [r['v3'] for r in old],
    'Google News cosine': [new[n]['gnews_cosine'] for n in names],
    'Word2Vec 300 local': [r['sgns'] for r in old],
    'Gaussian best (paper)': [r['gaussian_best'] for r in old],
    'Skip-gram 50D (paper)': [paper[n]['paper_sg50'] for n in names],
}
mean = {k: sum(v) / 9 for k, v in scores.items()}
with (OUT / 'mean9.csv').open('w', newline='', encoding='utf-8') as f:
    w = csv.writer(f); w.writerow(['model', *names, 'mean9'])
    for k, v in scores.items():
        w.writerow([k, *(f'{x:.2f}' for x in v), f'{mean[k]:.2f}'])
for k, v in mean.items():
    print(f'{k:24s} {v:.2f}')

mib = lambda b: b / 2**20
unary = mib(149459 * 900 * 4)
orange, dark = '#dd650d', '#48525b'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.linewidth': .8})
fig, ax = plt.subplots(figsize=(9.5, 6.5), dpi=200)
points = [('v4 default', 'Word2Energy v4 default', unary, orange, 'x', (18, 4)),
          ('v4 base', 'Word2Energy v4 base', unary, orange, 'x', (18, 0)),
          ('v3', 'Word2Energy v3', unary, orange, 'x', (18, 0)),
          ('Google News cosine', 'Word2Vec Google News', mib(3644258522), dark, 'o', (0, -18)),
          ('Word2Vec 300 local', 'Word2Vec 300 local', mib(158796 * 300 * 4), dark, 'o', (12, 0))]
for key, label, x, color, marker, (dx, dy) in points:
    ax.scatter(x, mean[key], marker=marker, color=color, s=64, linewidths=1.6, zorder=4)
    ax.annotate(f'{label}  {mean[key]:.1f}', (x, mean[key]), xytext=(dx, dy), textcoords='offset points',
                ha='left' if dx > 0 else 'center' if dx == 0 else 'right', va='center', color=color, fontsize=9,
                fontweight='bold' if key == 'v4 default' else 'normal')
for key, style in (('Gaussian best (paper)', '--'), ('Skip-gram 50D (paper)', ':')):
    ax.axhline(mean[key], ls=style, color='#777777', lw=1.1, zorder=2)
    ax.text(1000, mean[key] + .5, f'{key}  {mean[key]:.1f} (payload not reported)', fontsize=8.5, color='#666666')
ax.set_xscale('log'); ax.set_xlim(112, 8900); ax.set_ylim(40, 75)
ax.set_xticks([128, 256, 512, 1024, 2048, 4096, 8192], ['128', '256', '512', '1,024', '2,048', '4,096', '8,192'])
ax.xaxis.set_minor_locator(NullLocator())
ax.set_xlabel('Inference weight payload (MiB, logarithmic scale)')
ax.set_ylabel('Mean of 9 benchmarks (100 × Spearman)')
ax.grid(True, color='#c9c9c9', lw=.65); ax.set_axisbelow(True)
ax.legend(handles=[Line2D([0], [0], marker='x', color=orange, ls='none', label='Word2Energy'),
                   Line2D([0], [0], marker='o', color=dark, ls='none', label='Vector baseline')],
          loc='upper left', fontsize=9)
fig.text(.08, .96, 'Word2Energy: model size vs. word similarity', fontsize=15, fontweight='bold')
fig.text(.08, .925, 'Unweighted mean over 9 previously seen benchmarks; exploratory', fontsize=10, color='#555555')
fig.text(.08, .025, 'Gaussian best = best paper variant picked per benchmark, not one model. Training corpora differ. y-axis starts at 40.',
         fontsize=8, color='#555555')
fig.subplots_adjust(left=.11, right=.95, top=.87, bottom=.14)
fig.savefig(OUT / 'mean9_draft.png', bbox_inches='tight', pad_inches=.18)
