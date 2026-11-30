"""Pindaan 36 / G2 (spec frozen in commit 421eac9): local-vs-Modal parity and a mixing pilot on synthetic data.
Local helpers and the frozen decision rule; the Modal driver is scripts/modal_g2.py."""
from pathlib import Path
import sys
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import run_r5_thrml as R, run_z1g as Z, run_z1gpt as G, g23_common as C

TOL_HOST, TOL_TV, Z_MAX = 1e-12, 1e-12, 4.0
N_BIT, WARM_BIT, N_BITWISE = 200, 5, 3


def windows27(theta, mb):
    """[(id, params, w, cues)]: 11 G1 fixture windows + 16 minibatch windows at theta0."""
    from scripts import run_g1 as G1
    out = [(f'{name}:{i}', p, int(w), list(c)) for name, p, wins in G1.param_sets() for i, (w, c) in enumerate(wins)]
    return out + [(f'mb{i}', theta, w, c) for i, (w, c) in enumerate(mb)]


def k1_checks(theta, mb):
    cert = Z.certificate(Z.place(1), 1); f, P, sc, logZ = R.classical(theta); tv = []
    for w, cues in mb:
        for S in C.subsets(cues)[1:]:
            b, e, J = R.mapping(theta, logZ, w, S); tv.append(Z.exact_compare(b, e, J, 1)['tv_joint'])
    return {'certificate': cert, 'tv_max': float(max(tv)), 'n': len(tv), 'ok': bool(cert['ok'] and max(tv) <= TOL_TV)}


def bit_job(theta, w, cues, i):
    return C.pt_post(theta, w, cues, (36, i), (36, i), n=N_BIT, warm=WARM_BIT)


def pilot_specs(mb):
    return [(3*i + j, w, S) for i, (w, cues) in enumerate(mb) for j, S in enumerate(C.subsets(cues))]


def pilot_job(theta, w, S, pi):
    r = C.pt_post(theta, w, S, (36, 0, pi), (36, 0, pi)); r['post'] = pi; return r


def pilot_ok(rows, n_expected):
    keys = [r['post'] for r in rows]
    if len(rows) != n_expected or len(set(keys)) != n_expected or set(keys) != set(range(n_expected)):
        return False
    if any(not all(np.isfinite(r[k]) for k in ('z', 'mean', 'se', 'rhat', 'ess')) or not r['se'] > 0 for r in rows):
        return False
    return all(r['converged'] and abs(r['z']) <= Z_MAX for r in rows)


def decide(checks):
    fails = [k for k, v in checks.items() if not v]
    return ('g2_pass' if not fails else 'g2_fail'), fails
