"""Pindaan 28 / R5f (spec frozen in commit 0b25aff): as R5e (scripts/run_r5e.py) except
(1) 95% t interval (df = M-1) on the mean of r_hat_m on the probability scale, endpoints mapped to log-odds error,
(2) calibration with 2000 experiments per cell and threshold .0646 (= .05 + 3 MC SE), (3) new seeds (tag 28).
"""
from pathlib import Path
import json, math, sys, time
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import run_r5e as E, run_r5d as D, run_r5_thrml as R, run_r5b_pt as B
from word_energy.ising.exact_training import _imports

CAL_REPS = 2000; THRESH = .05 + 3*math.sqrt(.05*.95/2000); R_EXACT = .025664378


def run_job(params, arm, m):
    jax, _, _ = _imports(); t0 = time.perf_counter(); p = {k: np.asarray(v) for k, v in params.items()}
    key = jax.random.fold_in(jax.random.key(28), E.ARMS.index(arm)*100 + m); rng = np.random.default_rng(np.random.SeedSequence([28, E.ARMS.index(arm), m]))
    f, P, sc, logZ = R.classical(p); exact = R.exact_posterior(f, P, E.CENTER, E.CUES)
    x, extra, prof = D.pt_run(B.ladder(p, E.CENTER, E.CUES), key, rng, len(E.CUES), n=E.N_NORMAL if arm == 'normal' else E.N_LONG)
    st = B.stats_fc(x); r_hat = float(x.mean())
    return {'arm': arm, 'm': m, 'seed_key': [28, E.ARMS.index(arm), m], 'exact': exact, 'r_hat': r_hat,
            'e': E.logit(r_hat) - E.logit(exact) if 0 < r_hat < 1 else None, **st, **D.minority_stats(x, exact), **extra,
            'profile': prof | {'total_s': time.perf_counter() - t0}}


def prob_interval(r_hats, r, alpha=.05):
    """t interval on the mean of r_hat (probability scale), endpoints mapped to log-odds error (monotone)."""
    lo_p, hi_p, mu, se = E.t_interval(r_hats, alpha)
    lo = -math.inf if lo_p <= 0 else (math.inf if lo_p >= 1 else E.logit(lo_p) - E.logit(r))
    hi = math.inf if hi_p >= 1 else (-math.inf if hi_p <= 0 else E.logit(hi_p) - E.logit(r))
    return lo, hi, mu, se


def verdict(rows, cal_pass, brute_ok):
    norm = [r for r in rows if r['arm'] == 'normal']; keys = [(r['arm'], r['m']) for r in rows]; seeds = [tuple(r['seed_key']) for r in rows]
    expected = {('normal', m) for m in range(E.M_NORMAL)} | {('long', m) for m in range(E.M_LONG)}
    finite = all(isinstance(r['r_hat'], float) and math.isfinite(r['r_hat']) and math.isfinite(r['exact']) for r in rows)
    if not brute_ok or len(keys) != len(set(keys)) or set(keys) != expected or len(seeds) != len(set(seeds)) or not finite:
        return 'invalid_run', {}
    if not cal_pass:
        return 'measurement_not_calibrated', {}
    if sum(not E.diag_ok(r) for r in norm) > .2*len(norm):
        return 'inconclusive_mixing', {}
    lo, hi, mu, se = prob_interval([r['r_hat'] for r in norm], norm[0]['exact'])
    return E.classify_interval(lo, hi), {'mean_r_hat': mu, 'se': se, 'ci_logodds': [lo, hi]}


def calibrate(seed=281):
    rng = np.random.default_rng(np.random.SeedSequence([seed])); r = R_EXACT; cells = []; ok = True
    for L in E.CAL_L:
        for rho in E.CAL_RHO:
            rt = 1/(1 + math.exp(-(E.logit(r) + math.log(rho)))); dec = []
            for _ in range(CAL_REPS//50):
                rh = D.two_state(rt, L, 50*E.M_NORMAL, rng).mean(axis=(1, 2)).reshape(50, E.M_NORMAL)
                dec += [E.classify_interval(*prob_interval(row, r)[:2]) for row in rh]
            c = {'L': L, 'rho': rho, **{k: dec.count(k)/CAL_REPS for k in ('no_minority_bias_detected', 'minority_bias_within_margin', 'minority_bias_outside_margin', 'minority_inconclusive')}}
            if rho == 1.:
                c['pass'] = c['minority_bias_within_margin'] + c['minority_bias_outside_margin'] <= THRESH and c['minority_bias_outside_margin'] <= .01; ok &= c['pass']
            if rho == .5:
                c['pass'] = c['no_minority_bias_detected'] <= THRESH; ok &= c['pass']
            cells.append(c); print(json.dumps(c), flush=True)
    return {'cells': cells, 'threshold': THRESH, 'pass': bool(ok)}


if __name__ == '__main__':
    if sys.argv[1] == 'calibrate':
        out = calibrate(); Path(ROOT/'.r5f_cal.json').write_text(json.dumps(out, indent=1)); print('CAL pass', out['pass'])
