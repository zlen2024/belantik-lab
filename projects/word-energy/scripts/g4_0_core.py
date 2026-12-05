"""Pindaan 50a / G4-0 pure decision logic (sections 4, 5, 7). No I/O, no sampling backend, NumPy only.
Replaces run_g4_0.decide_g4_0 (which must not be used). Every function fails closed on missing, non-finite or ill-typed input.
"""
import math
import statistics

import numpy as np

from scripts import g4_vec as V

SEEDS = (17, 29, 43); T = 300; B = 16; N_POST = 3*B; N_ENV = N_CAL = 20; M_IID = 1000; R_LO = 1e-3; ALPHA = V.ALPHA_STAR
CHECKS = tuple(range(25, T + 1, 25)); D_FROM = 10; FACTOR = 1.25; LM_FLOOR = 1e-3; CAL_MAX_FAIL = 1; INCONCLUSIVE_AT = 3
ETA_UNIFORM = (.05, .1, .2, .4); ETA_LOCAL = (.5, 1., 2.); LOCAL_R = .05
ARMS = tuple((shape, sign*eta) for shape, etas in (('uniform', ETA_UNIFORM), ('local', ETA_LOCAL)) for eta in etas for sign in (1, -1))
BIAS_M = (3200, 1000)
COST_CAP, PROJECT_CAP, CONTROL_RESERVE, SAFETY = 4.0, 9.50, .15, 1.10          # Pindaan 50c section 3
MIN_STEPS = 20
STAGES = ('manifest', 'dp', 'parity', 'smoke', 'traj', 'control', 'power', 'mc', 'final')
LANES = ('exact', 'env', 'cal', 'bias', 'hyb', 'canary', 'mc', 'l4b', 'power')
ID_FIELDS = ('stage', 'lane', 'seed', 'arm', 'M', 'rep', 't', 'posterior', 'attempt')


def _finite(*xs):
    return all(np.isfinite(np.asarray(x, dtype=np.float64)).all() for x in xs)


def _is_int(x):
    return isinstance(x, (int, np.integer)) and not isinstance(x, (bool, np.bool_))


def make_id(stage, lane, **kw):
    if stage not in STAGES or lane not in LANES or set(kw) - set(ID_FIELDS[2:]):
        raise ValueError('bad id field')
    return (stage, lane) + tuple(kw.get(f) for f in ID_FIELDS[2:])


def unique_ids(ids):
    ids = [tuple(i) for i in ids]
    return len(ids) == len(set(ids)) and all(len(i) == len(ID_FIELDS) and i[0] in STAGES and i[1] in LANES for i in ids)


# ---------------------------------------------------------------- section 2 / 4: one posterior, one step

def read_posterior(x, r):
    """Rule A label for one cold trace x (32, 100) at oracle r. Labels: tested, unresolved_by_design, unresolved, ood.
    `x` may be None only when the posterior is excluded by design (decided from r before any reading)."""
    if not _finite(r) or not 0. <= r <= 1.:
        raise ValueError('oracle must be finite in [0, 1]')
    if min(r, 1. - r) < R_LO:
        return {'label': 'unresolved_by_design', 'p': None, 'reject': False, 'deg_far': False, 'K': None, 'tau': None, 'r': float(r)}
    x = np.asarray(x, dtype=np.float64)
    if x.shape != (V.C_CH, V.N_SMP) or not np.isin(x, (0., 1.)).all():
        raise ValueError('trace must be a binary (32, 100) array')
    res = V.rule_A(x[None], np.array([r])); cls = int(res['cls'][0]); p = float(res['p'][0])
    K = int(x.sum()); degenerate = K in (0, V.N); lam = V.N*min(r, 1. - r)
    tested = math.isfinite(p)
    return {'label': 'tested' if tested else ('ood' if cls == 3 else 'unresolved'), 'p': p if tested else None,
            'reject': bool(tested and p < ALPHA), 'deg_far': bool(degenerate and lam > 7.), 'K': K, 'tau': float(res['tau'][0]), 'r': float(r)}


def step_decision(reads, attempt):
    """reads: the 48 results of one attempt. Returns 'hybrid_reject', 'update', 'retry' or 'step_inconclusive_stop'."""
    if len(reads) != N_POST or attempt not in (0, 1):
        raise ValueError('a step needs 48 posteriors and attempt 0 or 1')
    if any(q['reject'] for q in reads):                              # never erased by a retry
        return 'hybrid_reject'
    labels = [q['label'] for q in reads]
    if sum(l == 'unresolved_by_design' for l in labels) >= INCONCLUSIVE_AT:
        return 'step_inconclusive_stop'                              # deterministic in theta_t: no retry
    if sum(l != 'tested' for l in labels) >= INCONCLUSIVE_AT or any(q['deg_far'] for q in reads):
        return 'retry' if attempt == 0 else 'step_inconclusive_stop'
    return 'update'


# ---------------------------------------------------------------- section 5: bias arms, L1 gates

def bias_r(r, shape, eta):
    """r' = sigmoid(logit r + eta); local arms act only where min(r, 1 - r) < .05."""
    r = np.asarray(r, dtype=np.float64)
    if shape not in ('uniform', 'local') or not _finite(r, eta) or np.any((r < 0) | (r > 1)):
        raise ValueError('bad bias input')
    e = math.exp(eta); out = r*e/(r*e + (1. - r))
    return np.where(np.minimum(r, 1. - r) < LOCAL_R, out, r) if shape == 'local' else out


def traj_stats(d, d_ref, rel_err, L_dev, L_exact):
    """d, d_ref, rel_err over t = 1..300 (updates); L_dev, L_exact at the 12 checkpoints. Returns D, G, Lm."""
    d, d_ref, rel_err, L_dev, L_exact = (np.asarray(a, dtype=np.float64) for a in (d, d_ref, rel_err, L_dev, L_exact))
    if d.shape != (T,) or d_ref.shape != (T,) or rel_err.shape != (T,) or L_dev.shape != (len(CHECKS),) or L_exact.shape != L_dev.shape:
        raise ValueError('wrong trajectory shapes')
    if not _finite(d, d_ref, rel_err, L_dev, L_exact) or np.any(d < 0) or np.any(rel_err < 0) or np.any(d_ref[D_FROM - 1:] <= 0):
        raise ValueError('non-finite or non-positive trajectory statistic')
    return {'D': float((d[D_FROM - 1:]/d_ref[D_FROM - 1:]).max()), 'G': float(rel_err.mean()), 'Lm': float(np.abs(L_dev - L_exact).max())}


def _stat_ok(s):
    return set(s) >= {'D', 'G', 'Lm'} and _finite(s['D'], s['G'], s['Lm']) and min(s['D'], s['G'], s['Lm']) >= 0


def limits(env):
    if len(env) != N_ENV or not all(_stat_ok(s) for s in env):
        raise ValueError('envelope needs 20 finite replicates')
    return {'D': FACTOR*max(s['D'] for s in env), 'G': FACTOR*max(s['G'] for s in env), 'Lm': max(LM_FLOOR, FACTOR*max(s['Lm'] for s in env))}


def violated(stats, lim, with_lm=True):
    if not _stat_ok(stats):
        raise ValueError('non-finite statistic')
    return [k for k in (('D', 'G', 'Lm') if with_lm else ('D', 'G')) if not stats[k] <= lim[k]]


def seed_gate(env, cal, hyb):
    """One seed. Calibration replicates are judged on D and G only."""
    lim = limits(env)
    if len(cal) != N_CAL:
        raise ValueError('calibration needs 20 replicates')
    n_cal_fail = sum(bool(violated(s, lim, with_lm=False)) for s in cal)
    bad = violated(hyb, lim)
    return {'limits': lim, 'n_cal_fail': n_cal_fail, 'calibration_ok': n_cal_fail <= CAL_MAX_FAIL, 'hybrid_violations': bad, 'hybrid_ok': not bad}


def eta_star(detected):
    """detected[(shape, eta, seed)] -> bool for every arm (M = 3200) and seed. Per shape and sign: smallest |eta| such that it
    and every larger one are detected on 3/3 seeds, else None."""
    if set(detected) != {(sh, e, s) for sh, e in ARMS for s in SEEDS} or not all(isinstance(v, (bool, np.bool_)) for v in detected.values()):
        raise ValueError('detection table incomplete or not boolean')
    out = {}
    for shape, etas in (('uniform', ETA_UNIFORM), ('local', ETA_LOCAL)):
        for sign in (1, -1):
            star = None
            for eta in sorted(etas, reverse=True):
                if not all(detected[(shape, sign*eta, s)] for s in SEEDS):
                    break
                star = eta
            out[f"{shape}{'+' if sign > 0 else '-'}"] = star
    return out


# ---------------------------------------------------------------- section 7: cost guard

def hard_cap(spent_usd, round_worst_usd, project_prior_usd):
    """50c 3.1, before every send: True = stop. spent + one worst round + control reserve against both caps."""
    vals = (spent_usd, round_worst_usd, project_prior_usd)
    if not _finite(*vals) or min(vals) < 0 or round_worst_usd <= 0:
        raise ValueError('bad cost input')
    need = spent_usd + round_worst_usd + CONTROL_RESERVE
    return bool(need > COST_CAP or project_prior_usd + need > PROJECT_CAP)


def cost_projection(spent_usd, step_seconds, steps_left, rate_upper, project_prior_usd):
    """50c 3.2, before a (seed, t): extrapolate the arithmetic mean only once MIN_STEPS entries exist; before that never pauses."""
    vals = (spent_usd, rate_upper, project_prior_usd)
    if not _finite(*vals) or min(vals) < 0 or rate_upper <= 0 or not _is_int(steps_left) or steps_left < 0:
        raise ValueError('bad cost input')
    if not all(_finite(x) and x > 0 for x in step_seconds):
        raise ValueError('bad cost input')
    if len(step_seconds) < MIN_STEPS:
        return {'n': len(step_seconds), 'mean_s': None, 'projection_usd': None, 'project_usd': None, 'paused': False}
    mean = statistics.fmean(step_seconds)
    proj = spent_usd + mean*steps_left*SAFETY*rate_upper + CONTROL_RESERVE
    project = project_prior_usd + proj
    return {'n': len(step_seconds), 'mean_s': mean, 'projection_usd': proj, 'project_usd': project,
            'paused': bool(proj > COST_CAP or project > PROJECT_CAP)}


# ---------------------------------------------------------------- control (Pindaan 50b): canary arm
CONTROL_TARGETS = (0, 1, 2, 3)               # C0, T1, T2, T3
CONTROL_ARMS = (0, 1)                        # without CF, with CF
CONTROL_KEYS = 20; CONTROL_N = len(CONTROL_TARGETS)*len(CONTROL_ARMS)*CONTROL_KEYS; ERR02 = .02
COUNT_FIELDS = ('flag', 'reject', 'flag_no_reject', 'err02', 'tested_no_reject_err02')


def control_ids():
    return [make_id('control', 'canary', arm=a, rep=k, posterior=t) for t in CONTROL_TARGETS for a in CONTROL_ARMS for k in range(CONTROL_KEYS)]


def control_row(x, oracle, posterior, arm, rep, trace_sha256):
    """One canary reading. Raises (never flags) on bad input or on a label that disagrees with the rule_A class."""
    if posterior not in CONTROL_TARGETS or arm not in CONTROL_ARMS or not (_is_int(rep) and 0 <= rep < CONTROL_KEYS):
        raise ValueError('bad canary id')
    q = read_posterior(x, oracle); x = np.asarray(x, dtype=np.float64)
    if q['label'] == 'unresolved_by_design':
        cls, mean = None, float(x.mean())
        if x.shape != (V.C_CH, V.N_SMP) or not np.isin(x, (0., 1.)).all():
            raise ValueError('trace must be a binary (32, 100) array')
    else:
        res = V.rule_A(x[None], np.array([oracle])); cls = int(res['cls'][0]); mean = float(x.mean())
        if (q['label'] == 'unresolved' and cls != 2) or (q['label'] == 'ood' and cls != 3):
            raise ValueError('label disagrees with the rule A class (non-finite p on a testable row)')
        if q['label'] == 'tested' and not _finite(q['p']):
            raise ValueError('tested row without a finite p')
        if not _finite(q['tau']):
            raise ValueError('non-finite tau')
    return {'posterior': posterior, 'arm': arm, 'rep': int(rep), 'label': q['label'], 'reject': q['reject'], 'p': q['p'], 'tau': q['tau'],
            'K': int(x.sum()), 'mean': mean, 'oracle': float(oracle), 'trace_sha256': trace_sha256, 'rule_cls': cls}


def control_counts(rows):
    ids = [make_id('control', 'canary', arm=q['arm'], rep=q['rep'], posterior=q['posterior']) for q in rows]
    if len(ids) != CONTROL_N or set(ids) != set(control_ids()):
        raise ValueError('canary needs exactly the 160 expected rows')
    out = {str(t): {str(a): dict.fromkeys(COUNT_FIELDS, 0) for a in CONTROL_ARMS} for t in CONTROL_TARGETS}
    for q in rows:
        c = out[str(q['posterior'])][str(q['arm'])]; passed_read = q['label'] == 'tested' and not q['reject']; err = abs(q['mean'] - q['oracle']) >= ERR02
        c['flag'] += int(not passed_read); c['reject'] += int(q['reject']); c['flag_no_reject'] += int(not passed_read and not q['reject'])
        c['err02'] += int(err); c['tested_no_reject_err02'] += int(passed_read and err)
    return out


def control_passed(counts):
    return bool(counts['1']['0']['flag'] >= 18 and counts['2']['0']['flag'] >= 18 and sum(counts[str(t)]['1']['flag'] for t in CONTROL_TARGETS) <= 4)


def control_record_valid(ctl):
    """Schema checks of Pindaan 50b for a record with status 'ok'."""
    if ctl['status'] != 'ok' or not _is_int(ctl['n_rows']) or ctl['n_rows'] != CONTROL_N:
        return False
    if len(ctl['ids']) != CONTROL_N or set(tuple(i) for i in ctl['ids']) != set(control_ids()):
        return False
    counts = ctl['counts']
    if set(counts) != {str(t) for t in CONTROL_TARGETS} or any(set(v) != {str(a) for a in CONTROL_ARMS} for v in counts.values()):
        return False
    for v in counts.values():
        for c in v.values():
            if set(c) != set(COUNT_FIELDS) or not all(_is_int(n) and 0 <= n <= CONTROL_KEYS for n in c.values()) or c['flag'] != c['reject'] + c['flag_no_reject']:
                return False
    return isinstance(ctl['passed'], bool) and ctl['passed'] == control_passed(counts)


# ---------------------------------------------------------------- section 7: verdict

def classical_ids():
    """The 207 classical trajectories (exact, 20 env, 20 cal, 28 bias per seed)."""
    out = []
    for s in SEEDS:
        out.append(make_id('traj', 'exact', seed=s))
        out += [make_id('traj', lane, seed=s, rep=k, M=M_IID) for lane, n in (('env', N_ENV), ('cal', N_CAL)) for k in range(n)]
        out += [make_id('traj', 'bias', seed=s, arm=a, M=M) for a in range(len(ARMS)) for M in BIAS_M]
    return out


def traj_coverage_ok(ids, complete):
    ids = {tuple(i) for i in ids}
    if not set(classical_ids()) <= ids:
        return False
    return not complete or all(make_id('traj', 'hyb', seed=s, t=t, posterior=i, attempt=0) in ids for s in SEEDS for t in range(T) for i in range(N_POST))


def decide_g4_0(rec):
    """rec: {stage_name: record}. Returns one of g4_0_invalid / g4_0_rule_fail / g4_0_controls_fail / g4_0_envelope_fail /
    g4_0_pass, or the status 'paused_cost' (not a verdict). Each record needs status, ids, manifest_sha and n_runs."""
    if not isinstance(rec, dict) or set(rec) - set(STAGES) or 'manifest' not in rec:
        return 'g4_0_invalid'
    man = rec['manifest']
    try:
        if man.get('mc') not in ('approved', 'not_approved') or not isinstance(man['manifest_sha'], str) or not man['manifest_sha']:
            return 'g4_0_invalid'
        ids = []
        for name, r in rec.items():
            if r['manifest_sha'] != man['manifest_sha'] or r['status'] not in ('ok', 'fail', 'paused_cost') or not _is_int(r['n_runs']) or r['n_runs'] != 1:
                return 'g4_0_invalid'                                # stale chunk, unknown status or repeated run
            if any(i[0] != name for i in r['ids']):
                return 'g4_0_invalid'
            ids += r['ids']
        if not unique_ids(ids):
            return 'g4_0_invalid'
        if 'control' in rec and not control_record_valid(rec['control']):
            return 'g4_0_invalid'                                # Pindaan 50b: status 'ok' and a consistent record only
        # dp / parity failure stops the run: later stages are legitimately absent
        for name in ('dp', 'parity'):
            if man['status'] != 'ok':
                return 'g4_0_invalid'
            if name not in rec:
                return 'g4_0_invalid'
            r = rec[name]
            if name == 'dp':
                sups = r['sups']; dom = r['rho_dom']
                if not _finite(list(sups.values())) or min(sups.values()) < 0:
                    return 'g4_0_invalid'
                need = [k for k in sups if dom is not None and k <= dom + 1e-12]
                if r['status'] != 'ok' or dom not in (.4, .35, .3) or len(need) != int(round(dom/.05)) + 1 or max(sups[k] for k in need) > r['u_eff'] or not r['u_eff'] <= .01/86400*(1 + 1e-12):
                    return 'g4_0_rule_fail'
            else:
                if not _is_int(r['n_mismatch']) or not _is_int(r['n_ood']) or min(r['n_mismatch'], r['n_ood']) < 0:
                    return 'g4_0_invalid'
                if r['status'] != 'ok' or r['n_mismatch'] or r['n_ood']:
                    return 'g4_0_rule_fail'
        if any(r['status'] == 'paused_cost' for r in rec.values()):
            return 'paused_cost'
        required = ['smoke', 'traj', 'control', 'power'] + (['mc'] if man['mc'] == 'approved' else [])
        if any(n not in rec for n in required):
            return 'g4_0_invalid'
        sm = rec['smoke']
        if sm['status'] != 'ok' or not _is_int(sm['n_equal']) or sm['n_equal'] != N_POST or sm['traj_t0_equal'] is not True:
            return 'g4_0_invalid'
        tr = rec['traj']
        if not _is_int(tr['n_classical']) or tr['n_classical'] != 207 or tr['fixtures_ok'] is not True:
            return 'g4_0_invalid'
        if not traj_coverage_ok(tr['ids'], tr['stop_reason'] is None):          # invalid precedes every other verdict
            return 'g4_0_invalid'
        ctl = rec['control']
        if rec['power']['status'] != 'ok' or not _is_int(rec['power']['n_cells']) or rec['power']['n_cells'] != 80:
            return 'g4_0_invalid'
        if ctl['passed'] is False:
            return 'g4_0_controls_fail'
        stop = tr['stop_reason']
        if stop in ('hybrid_reject', 'step_inconclusive_stop'):
            return 'g4_0_envelope_fail'
        if stop is not None or set(tr['gates']) != set(SEEDS):
            return 'g4_0_invalid'
        gates = tr['gates'].values()
        if not all(isinstance(g['hybrid_ok'], bool) and _is_int(g['n_cal_fail']) and 0 <= g['n_cal_fail'] <= N_CAL for g in gates):
            return 'g4_0_invalid'
        if any(not g['hybrid_ok'] or g['n_cal_fail'] > CAL_MAX_FAIL for g in gates):
            return 'g4_0_envelope_fail'
        return 'g4_0_pass'
    except (KeyError, TypeError, ValueError, AttributeError, IndexError):
        return 'g4_0_invalid'
