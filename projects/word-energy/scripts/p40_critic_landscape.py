"""P40 critic diagnostic (exploratory): exact landscape of the hard P40 windows (theta from .p40_critic_theta.npz).
For each window and subset: mapping vs oracle vs gadget-marginal posterior; per-cue 6-leaf cluster structure given h;
per kappa rung the exact stationary one-step h-flip probability of h | leaves (logical graph) and of h | aux (gadget graph,
leaves at stationarity) - a two-state lumped indicator of the Gibbs time scale of h. Also a random reference window set.
"""
from pathlib import Path
import json, math, sys
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import run_r5_thrml as R, run_r5b_pt as B, run_z1g as Z, run_p38 as Q

WINDOWS = {'t5_w150': (5, 150, [53, 1716]), 't6_w444': (6, 444, [56, 1285])}


def theta(t):
    with np.load(ROOT/'.p40_critic_theta.npz') as z:
        return {k.split('__', 1)[1]: np.asarray(z[k]) for k in z.files if k.startswith(f't{t}__')}


def states(n):
    return (2*((np.arange(1 << n)[:, None] >> np.arange(n)) & 1) - 1).astype(float)


def flip_rates(b, e, J, k):
    """Exact stationary h-flip probability per Gibbs update of h, logical graph (h | all leaves) and gadget (h | aux)."""
    S, lw = Z.logical_logweights(b, e, J, k, False); p = np.exp(lw - lw.max()); p /= p.sum()
    # logical: field on h from leaves = b0 + sum_d kappa_d u_d
    hx = S[:, 0]; field = b[0] + sum(j*S[:, y] for (x, y), j in zip(e, J) if x == 0)
    p_flip = 1/(1 + np.exp(2*hx*field))            # P(h_new = -h | leaves)
    logical = float((p*p_flip).sum())
    return logical


def cluster(p, logZ, w, c, h):
    """6-leaf cluster of cue c given h: entropy, top-2 modes and their log-weight gap, Hamming distance."""
    b, e, J = R.mapping(p, logZ, w, [c]); S = states(6); lw = S@b[1:] + h*(S@J[:6])
    for (x, y), j in zip(e[6:], J[6:]):
        lw += j*S[:, x - 1]*S[:, y - 1]
    q = np.exp(lw - lw.max()); q /= q.sum(); o = np.argsort(-q)
    return {'top_p': [float(q[o[0]]), float(q[o[1]])], 'top_states': [S[o[0]].astype(int).tolist(), S[o[1]].astype(int).tolist()],
            'max_internal_J': float(np.abs(J[6:]).max()), 'gadget_a_max': float(max(.5*math.acosh(math.exp(2*abs(j))) for j in J[6:])),
            'leaf_bias': b[1:7].round(2).tolist(), 'kappa': J[:6].round(2).tolist()}


def analyse(p, w, cues):
    f, P, sc, logZ = R.classical(p); out = {}
    for j, S in enumerate(Q.subsets(cues)):
        b, e, J = R.mapping(p, logZ, w, S); k = len(S); oracle = R.exact_posterior(f, P, w, S)
        brute = R.brute_posterior(b, e, J); gad = Z.p_h(b, e, J, k)
        rungs = [{'kappa_scale': s, 'flip_logical': flip_rates(bb, ee, JJ, k), 'r_exact': R.brute_posterior(bb, ee, JJ), 'b_h': float(bb[0])}
                 for s, (bb, ee, JJ, _) in zip(B.LADDER, B.ladder(p, w, S))]
        # posterior conditional on cue-cluster modes: P(h=+1 | leaves) at the h-conditional modes
        out[['S', 'S\\1', 'S\\2'][j]] = {'cues': S, 'oracle': oracle, 'brute_minus_oracle': brute - oracle, 'gadget_minus_oracle': gad - oracle,
                                          'b_h': float(b[0]), 'rungs': rungs}
    out['clusters'] = {int(c): {h: cluster(p, logZ, w, c, h) for h in (1, -1)} for c in cues}
    return out


def reference(p, t, n=48):
    """flip_logical at the cold rung for all 48 posteriors of the same seed-17 step (window list from .p40_results.json)."""
    rows = [r for r in json.loads((ROOT/'.p40_results.json').read_text())['rows'] if r['seed'] == 17 and r['t'] == t]
    f, P, sc, logZ = R.classical(p); res = []
    for r in sorted(rows, key=lambda r: r['post']):
        b, e, J = R.mapping(p, logZ, r['w'], r['cues']); res.append((r['post'], round(flip_rates(b, e, J, len(r['cues'])), 4), round(r['tau'], 1), round(r['z'], 2)))
    return res


if __name__ == '__main__':
    rep = {}
    for name, (t, w, cues) in WINDOWS.items():
        p = theta(t); rep[name] = analyse(p, w, cues); rep[name]['reference_cold_flip_vs_tau'] = reference(p, t)
    print(json.dumps(rep, indent=1, default=float))
