"""Pindaan 27 / R5e (spec frozen in commit c519f2c): minority-mass replication on W* = 20261224:pure:c10:k2.
PT-normal (M=20, 500+2000 segments) decides; PT-long (M=10, 500+8000) is descriptive. Run-level e_m = logit(r_hat_m) - logit(r);
95% t interval on mean e (df = M-1). Calibration on two-state chains near the odds x2 margin precedes any Modal run.
"""
from pathlib import Path
import json, math, sys, time
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import run_r5d as D, run_r5_thrml as R, run_r5b_pt as B
from word_energy.ising.exact_training import _imports

G, COND, CENTER, CUES = 20261224, 'pure', 10, [100, 194]; M_NORMAL, M_LONG = 20, 10; N_NORMAL, N_LONG = 2000, 8000
DELTA = math.log(2); RHAT_MAX, MIN_EXC = 1.05, 30; ARMS = ('normal', 'long')
CAL_L = (3, 6, 12); CAL_RHO = (1., .7, .5, .35); CAL_REPS = 500


def load_window(client=None):
    from mlflow.tracking import MlflowClient
    from word_energy.tracking import tracking_uri
    from scripts import run_ising_b_warm as W, run_ising_b_purity as P
    client = client or MlflowClient(tracking_uri()); exp = client.get_experiment_by_name(R.EXPERIMENT)
    data = P.generate17(G, COND); run, _, p = W.load(client, exp, 'loo_warm', G, COND, 17, P.data_hash(data))
    return {k: np.asarray(v) for k, v in p.items()}, run.info.run_id


def logit(p):
    return math.log(p/(1 - p))


def run_job(params, arm, m):
    jax, _, _ = _imports(); t0 = time.perf_counter(); p = {k: np.asarray(v) for k, v in params.items()}
    key = jax.random.fold_in(jax.random.key(27), ARMS.index(arm)*100 + m); rng = np.random.default_rng(np.random.SeedSequence([27, ARMS.index(arm), m]))
    f, P, sc, logZ = R.classical(p); exact = R.exact_posterior(f, P, CENTER, CUES)
    x, extra, prof = D.pt_run(B.ladder(p, CENTER, CUES), key, rng, len(CUES), n=N_NORMAL if arm == 'normal' else N_LONG)
    st = B.stats_fc(x); r_hat = float(x.mean())
    return {'arm': arm, 'm': m, 'seed_key': [27, ARMS.index(arm), m], 'exact': exact, 'r_hat': r_hat, 'e': logit(r_hat) - logit(exact) if 0 < r_hat < 1 else None,
            **st, **D.minority_stats(x, exact), **extra, 'profile': prof | {'total_s': time.perf_counter() - t0}}


def t_interval(e, alpha=.05):
    from scipy.stats import t as tdist
    e = np.asarray(e, float); n = len(e); mu = float(e.mean()); se = float(e.std(ddof=1)/math.sqrt(n)); q = float(tdist.ppf(1 - alpha/2, n - 1))
    return mu - q*se, mu + q*se, mu, se


def classify_interval(lo, hi):
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return 'minority_inconclusive'
    if hi < -DELTA or lo > DELTA:
        return 'minority_bias_outside_margin'
    if -DELTA <= lo and hi <= DELTA:
        return 'no_minority_bias_detected' if lo <= 0 <= hi else 'minority_bias_within_margin'
    return 'minority_inconclusive'


def diag_ok(r):
    return (not r['degenerate']) and r['rhat'] <= RHAT_MAX and r['complete_excursions'] >= MIN_EXC


def verdict(rows, cal_pass, brute_ok):
    norm = [r for r in rows if r['arm'] == 'normal']; keys = [(r['arm'], r['m']) for r in rows]; seeds = [tuple(r['seed_key']) for r in rows]
    expected = {('normal', m) for m in range(M_NORMAL)} | {('long', m) for m in range(M_LONG)}
    finite = all(r['e'] is not None and math.isfinite(r['e']) and math.isfinite(r['r_hat']) for r in rows)
    if not brute_ok or len(keys) != len(set(keys)) or set(keys) != expected or len(seeds) != len(set(seeds)) or not finite:
        return 'invalid_run', {}
    if not cal_pass:
        return 'measurement_not_calibrated', {}
    if sum(not diag_ok(r) for r in norm) > .2*len(norm):
        return 'inconclusive_mixing', {}
    lo, hi, mu, se = t_interval([r['e'] for r in norm])
    return classify_interval(lo, hi), {'mean_e': mu, 'se': se, 'ci': [lo, hi]}


def calibrate(seed=271):
    rng = np.random.default_rng(np.random.SeedSequence([seed])); r = .025664378; cells = []; ok = True
    for L in CAL_L:
        for rho in CAL_RHO:
            rt = 1/(1 + math.exp(-(logit(r) + math.log(rho)))); dec = []
            for _ in range(CAL_REPS//50):                                        # 50 experiments x M runs per batch (memory)
                X = D.two_state(rt, L, 50*M_NORMAL, rng)                         # (50*M runs, 32 chains, 2000); state 1 = minority (h=+1 since r<.5)
                rh = X.mean(axis=(1, 2)).reshape(50, M_NORMAL)
                for row in rh:
                    e = [logit(v) - logit(r) for v in row if 0 < v < 1]
                    dec.append(classify_interval(*t_interval(e)[:2]) if len(e) == M_NORMAL else 'minority_inconclusive')
            c = {'L': L, 'rho': rho, **{k: dec.count(k)/CAL_REPS for k in ('no_minority_bias_detected', 'minority_bias_within_margin', 'minority_bias_outside_margin', 'minority_inconclusive')}}
            if rho == 1.:
                c['pass'] = c['minority_bias_within_margin'] + c['minority_bias_outside_margin'] <= .07 and c['minority_bias_outside_margin'] <= .01; ok &= c['pass']
            if rho == .5:
                c['pass'] = c['no_minority_bias_detected'] <= .07; ok &= c['pass']
            cells.append(c); print(json.dumps(c), flush=True)
    return {'cells': cells, 'pass': bool(ok)}


if __name__ == '__main__':
    if sys.argv[1] == 'calibrate':
        out = calibrate(); Path(ROOT/'.r5e_cal.json').write_text(json.dumps(out, indent=1)); print('CAL pass', out['pass'])
