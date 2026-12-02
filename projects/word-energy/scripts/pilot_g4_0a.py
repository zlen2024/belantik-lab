"""Exploratory pilot for the Pindaan 50a v3 draft (NOT G4-0; no data beyond the already-read P48 oracles; USD 0).
Compares candidate "testable" rules on the same simulated two-state Markov chains (32 chains x 100 readings):
  R2  : the draft-v2 rule (oracle-variance z* with estimated tau-hat, binomial when lambda < 20)         -> expected miscalibrated (Opus N1)
  A   : fixed tau_max = 4 (variance r(1-r)*4/N, binomial n = N/4); tau-hat > 4 -> out_of_domain
  B   : Student t31 reference for the between-chain statistic z_b (two-sided)
Classes common to all: degenerate (p = (1-r)^C or r^C; lambda > 7 and p >= alpha* -> unresolved), unresolved (< 5 minority readings), testable.
  .venv/Scripts/python scripts/pilot_g4_0a.py [--n 1000000] [--workers 11]
Cells: rho in {0, .2, .4, .55} x r in {.003, .01, .1, .5}. Output .pilot_g4_0a.json
"""
from pathlib import Path
import json
import math
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
C_CH, N_SMP = 32, 100; N = C_CH*N_SMP; ALPHAS = (1e-3, 1e-4, 1e-5, 1e-6); ALPHA_STAR = 5e-8; TAU_MAX = 4.
RHOS = (0., .2, .4, .55); RS = (.003, .01, .1, .5); F_OUT = ROOT/'.pilot_g4_0a.json'


def classify_and_p(x, r, st):
    """One simulated trace -> dict of class and p-values for the rules R2, A, B (p = None when the rule does not test the trace)."""
    from scipy.stats import binomtest, t as student
    m = st['mean']; k_pos = int(round(m*N)); minority = min(k_pos, N - k_pos); out = {'cls': None, 'R2': None, 'A': None, 'B': None}
    if st['degenerate']:
        p_deg = (1. - r)**C_CH if m == 0. else r**C_CH
        lam = N*min(r, 1. - r)
        if lam > 7. and p_deg >= ALPHA_STAR:
            out['cls'] = 'unresolved'
        else:
            out['cls'] = 'degenerate'; out['R2'] = out['A'] = out['B'] = p_deg
        return out
    if minority < 5:
        out['cls'] = 'unresolved'; return out
    tau = max(1., N/st['ess']) if st['ess'] > 0 else float(N)
    # R2 (draft v2): estimated tau
    n_eff = N/tau; lam2 = n_eff*min(r, 1. - r)
    if lam2 >= 20.:
        z = (m - r)/math.sqrt(r*(1. - r)/n_eff); out['R2'] = math.erfc(abs(z)/math.sqrt(2.))
    else:
        n = max(1, int(round(n_eff))); out['R2'] = float(binomtest(min(n, max(0, int(round(m*n_eff)))), n, r).pvalue)
    # B: t31 reference for the between-chain statistic
    if st['se'] > 0:
        out['B'] = float(2.*student.sf(abs((m - r)/st['se']), C_CH - 1))
    # A: fixed tau_max
    if tau > TAU_MAX:
        out['cls'] = 'out_of_domain'; return out
    out['cls'] = 'testable'; n_a = N/TAU_MAX; lam_a = n_a*min(r, 1. - r)
    if lam_a >= 20.:
        z = (m - r)/math.sqrt(r*(1. - r)*TAU_MAX/N); out['A'] = math.erfc(abs(z)/math.sqrt(2.))
    else:
        n = int(round(n_a)); out['A'] = float(binomtest(min(n, max(0, int(round(m*n_a)))), n, r).pvalue)
    return out


def cell(args):
    rho, r, n_tests, seed = args
    from scripts import run_g4_0 as G, run_r5b_pt as B
    rng = np.random.default_rng(np.random.SeedSequence([50, 7, seed])); counts = {k: np.zeros(len(ALPHAS), dtype=np.int64) for k in ('R2', 'A', 'B')}; cls_n = {}
    tested = {k: 0 for k in ('R2', 'A', 'B')}; done = 0; Bsz = 2000
    while done < n_tests:
        b = min(Bsz, n_tests - done); x = G.markov_chains(rng, np.full(b, r), np.full(b, rho))
        for i in range(b):
            xi = x[i].astype(np.float64); st = B.stats_fc(xi); o = classify_and_p(xi, r, st); cls_n[o['cls']] = cls_n.get(o['cls'], 0) + 1
            for k in ('R2', 'A', 'B'):
                if o[k] is not None:
                    tested[k] += 1; counts[k] += np.array([o[k] < a for a in ALPHAS])
        done += b
    return {'rho': rho, 'r': r, 'n': n_tests, 'classes': cls_n, 'tested': tested, 'rejections': {k: v.tolist() for k, v in counts.items()}}


def main():
    n = int(sys.argv[sys.argv.index('--n') + 1]) if '--n' in sys.argv else 1_000_000; workers = int(sys.argv[sys.argv.index('--workers') + 1]) if '--workers' in sys.argv else 11
    from concurrent.futures import ProcessPoolExecutor
    jobs = [(rho, r, n, i) for i, (rho, r) in enumerate((rho, r) for rho in RHOS for r in RS)]; t0 = time.monotonic(); res = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for out in ex.map(cell, jobs):
            res.append(out); print('CELL', out['rho'], out['r'], out['classes'], {k: v[:3] for k, v in out['rejections'].items()}, round(time.monotonic() - t0), 's', flush=True)
            F_OUT.write_text(json.dumps({'n_per_cell': n, 'alphas': ALPHAS, 'cells': res}, indent=1))
    print('PILOT done', round(time.monotonic() - t0), 's', flush=True)


if __name__ == '__main__':
    main()
