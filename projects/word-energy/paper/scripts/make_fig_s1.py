"""S1/S1b per-target paired differences by difficulty tertile, and tertile mean AUCs.

Read-only. Reads only the recorded per-target AUCs of the S1 decision run and the
S1b run, and the tertile label of each pair from the S1 fixture record (MLflow artifacts):
  mlruns/36/5b9230d902e244428a81889ff90ae045/artifacts/results.json   (s1-decision)
  mlruns/36/943e5e88ec024f31921b40be080374c7/artifacts/results.json   (s1b-b2d6)
  mlruns/36/c706698cfca24d9cb675e43580de258c/artifacts/fixture.json   (s1-v4-fixture)
No `eval_*` key and no evaluation data are read. Run from projects/word-energy:
    .venv/Scripts/python -I paper/scripts/make_fig_s1.py
"""
import json
import pathlib

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
A = ROOT / 'mlruns' / '36'
s1 = json.loads((A / '5b9230d902e244428a81889ff90ae045/artifacts/results.json').read_text(encoding='utf-8'))['per_target']
s1b = json.loads((A / '943e5e88ec024f31921b40be080374c7/artifacts/results.json').read_text(encoding='utf-8'))['per_target']
pairs = json.loads((A / 'c706698cfca24d9cb675e43580de258c/artifacts/fixture.json').read_text(encoding='utf-8'))['pairs']


def key(r):
    t = r['target']
    return tuple(t) if isinstance(t, list) else t


def pair_key(p):
    return p['a_word'] + '/' + p['b_word']


tert = {pair_key(p): p['tertile'] for p in pairs}
b6 = {key(r): r.get('auc_B2d6_bal') for r in s1b if r['kind'] == 'random' and r['included']}
rows = []
for r in s1:
    if r['kind'] != 'random' or not r['included']:
        continue
    k = key(r)
    t = tert.get(k)
    rows.append((t, r['auc_IB2_bal'], r['auc_B2_bal'], b6[k]))
assert len(rows) == 35 and all(t is not None for t, *_ in rows), (len(rows), [t for t, *_ in rows][:5])

names = sorted({t for t, *_ in rows}, key=str)
print('tertile labels:', names)
for t in names + ['all']:
    sel = [r for r in rows if t == 'all' or r[0] == t]
    ib, b2, b6m = (np.mean([r[i] for r in sel]) for i in (1, 2, 3))
    print(f'{t}: n={len(sel)} IB2={ib:.3f} B2={b2:.3f} B2d6={b6m:.3f} '
          f'IB2-B2={ib - b2:+.4f} B2d6-IB2={b6m - ib:+.4f}')

order = [n for n in ('mudah', 'sederhana', 'sukar') if n in names] or names
label = {'mudah': 'easy', 'sederhana': 'medium', 'sukar': 'hard'}
plt.rcParams.update({'font.size': 9, 'font.family': 'serif'})
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.4), constrained_layout=True, sharey=True)
rng = np.random.default_rng(0)
for j, (col, ttl) in enumerate(((lambda r: r[1] - r[2], r'IB2 $-$ B2'), (lambda r: r[3] - r[1], r'B2-d6 $-$ IB2'))):
    for i, t in enumerate(order):
        v = np.array([col(r) for r in rows if r[0] == t])
        ax[j].scatter(i + rng.uniform(-.12, .12, len(v)), v, s=10, color='#4d4d4d', alpha=.8)
        ax[j].plot([i - .25, i + .25], [v.mean()] * 2, color='#b2182b', lw=2)
    ax[j].axhline(0, color='k', lw=.6)
    ax[j].set_xticks(range(len(order)))
    ax[j].set_xticklabels([label.get(t, str(t)) for t in order])
    ax[j].set_title(f'({"ab"[j]}) per-target {ttl}', fontsize=9)
ax[0].set_ylabel(r'$\Delta$ AUC$_\mathrm{bal}$')
out = ROOT / 'paper' / 'figures' / 's1_per_target.pdf'
fig.savefig(out)
print('wrote', out)
