"""Figure: sampler fidelity of P40 (PT only) vs P44 (PT + cluster flip).

Read-only: uses only the recorded `rows` of .p40_results.json and .p44_results.json
(per-posterior z against exact enumeration, and integrated autocorrelation time tau).
No training, no data. Run from projects/word-energy:
    .venv/Scripts/python -I paper/scripts/make_fig_p40_p44.py
Writes paper/figures/p40_p44_fidelity.pdf and prints the summary numbers it plots.
"""
import json
import pathlib

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / 'paper' / 'figures' / 'p40_p44_fidelity.pdf'


def load(name):
    rows = json.loads((ROOT / name).read_text(encoding='utf-8'))['rows']
    z = np.array([r['z'] for r in rows], dtype=float)
    tau = np.array([r['tau'] for r in rows], dtype=float)
    return z, tau


z40, t40 = load('.p40_results.json')
z44, t44 = load('.p44_results.json')
for name, z, t in (('P40', z40, t40), ('P44', z44, t44)):
    print(f'{name}: n={len(z)} max|z|={np.nanmax(np.abs(z)):.2f} mean z={np.nanmean(z):.3f} '
          f'sd z={np.nanstd(z):.2f} max tau={np.nanmax(t):.1f} median tau={np.nanmedian(t):.2f}')

plt.rcParams.update({'font.size': 9, 'font.family': 'serif'})
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.5), constrained_layout=True)
bins = np.linspace(-10, 10, 81)
ax[0].hist(z40, bins=bins, histtype='step', color='#b2182b', lw=1.2, label=f'P40: PT ($n={len(z40)}$)')
ax[0].hist(z44, bins=bins, histtype='step', color='#2166ac', lw=1.2, label=f'P44: PT+CF ($n={len(z44)}$)')
ax[0].axvline(4.53, color='#b2182b', ls=':', lw=0.8)
ax[0].axvline(-4.53, color='#b2182b', ls=':', lw=0.8)
ax[0].axvline(4.45, color='#2166ac', ls='--', lw=0.8)
ax[0].axvline(-4.45, color='#2166ac', ls='--', lw=0.8)
ax[0].set_yscale('log')
ax[0].set_xlabel(r'$z=(\hat r - r)/\widehat{\mathrm{SE}}$ vs. exact')
ax[0].set_ylabel('posteriors')
ax[0].legend(frameon=False, fontsize=7, loc='upper left')
ax[0].set_title('(a) posterior error', fontsize=9)

tb = np.logspace(0, np.log10(max(np.nanmax(t40), np.nanmax(t44)) * 1.2), 40)
ax[1].hist(np.clip(t40, 1, None), bins=tb, histtype='step', color='#b2182b', lw=1.2, label='P40: PT')
ax[1].hist(np.clip(t44, 1, None), bins=tb, histtype='step', color='#2166ac', lw=1.2, label='P44: PT+CF')
ax[1].set_xscale('log')
ax[1].set_yscale('log')
ax[1].set_xlabel(r'$\tau$ (PT segments, clipped at 1)')
ax[1].legend(frameon=False, fontsize=7)
ax[1].set_title(r'(b) mixing', fontsize=9)

OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT)
print('wrote', OUT)
