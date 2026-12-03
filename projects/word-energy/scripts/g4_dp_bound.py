"""Pindaan 50a, stages `dp` and `parity`: exact DP interval bound for rule A under the stationary two-state Markov null.

Basis: the Opus v4 critic's DP (rule A's reject set depends only on K; the OOD filter only removes rejections).
Interval bound for r in [a, b] with one regime inside: U <= P_a(K <= Lmax) + P_b(K >= Hmin), using K stochastically increasing in r
(rho >= 0) and nondecreasing thresholds (checked at 5 sub-points on binomial intervals: evidence, not proof). Floating point, so
the reported sup is rounded up by a relative 1e-6. Pure NumPy/SciPy; parity imports the two frozen kernels.
"""
from pathlib import Path
import math
import sys

import numpy as np
from scipy.special import erfc

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import g4_vec as V

C, NS = V.C_CH, V.N_SMP; N = C*NS; NA = int(N/V.TAU_MAX); ALPHA = V.ALPHA_STAR
R_LO = 1e-3; M_TESTS = 48*3*300*2; U_EFF = .01/M_TESTS
RHO_GRID = tuple(round(.05*i, 2) for i in range(9)); RHO_FALLBACK = (.4, .35, .3)
N_LOG = 3000; ROUND_UP = 1. + 1e-6


def r_grid(n_log=N_LOG, r_lo=R_LO):
    """Log grid on [r_lo, .5] plus the frozen mandatory points (each with its float neighbours)."""
    r_deg = 1. - (ALPHA/2.)**(1./C)
    special = [.025, r_deg, 5./N, r_lo, .5]
    pts = [x for s in special for x in (np.nextafter(s, 0.), s, np.nextafter(s, 1.))]
    rs = np.unique(np.concatenate([np.geomspace(r_lo, .5, n_log), pts]))
    return rs[(rs >= r_lo) & (rs <= .5)]


def mirror_grid(rs):
    """The r > .5 side. Rule A is NOT mirror-symmetric (k = (K+2)//4 breaks it for K = 2 mod 4), so it is certified separately."""
    return np.unique(1. - rs)


def total_pmf(r, rho):
    """pmf of K = ones in C independent stationary chains of length NS."""
    p11 = r + rho*(1. - r); p01 = r*(1. - rho)
    f0 = np.zeros(NS + 1); f1 = np.zeros(NS + 1); f0[0] = 1. - r; f1[1] = r
    for _ in range(1, NS):
        g0 = f0*(1. - p01) + f1*(1. - p11); g1 = np.zeros(NS + 1); g1[1:] = (f0*p01 + f1*p11)[:-1]; f0, f1 = g0, g1
    p = f0 + f1
    for _ in range(5):                       # 32 = 2^5; direct convolution keeps the tails accurate
        p = np.convolve(p, p)
    return np.clip(p, 0., None)


def is_normal(r):
    return NA*min(r, 1. - r) >= 20.


def reject_mask(r, branch=None, deg0=None, degN=None):
    """Rule A rejection set over K = 0..N at oracle r, OOD ignored (upper bound). Overrides fix an interval's interior regime."""
    K = np.arange(N + 1); rej = np.zeros(N + 1, bool); normal = is_normal(r) if branch is None else branch
    rej[0] = (min(1., 2.*(1. - r)**C) < ALPHA) if deg0 is None else deg0
    rej[N] = (min(1., 2.*r**C) < ALPHA) if degN is None else degN
    if normal:
        p = erfc(np.abs((K/N - r)/math.sqrt(r*(1. - r)*V.TAU_MAX/N))/math.sqrt(2.))
    else:
        p = V.binom_two_sided_p(np.arange(NA + 1), NA, np.full(NA + 1, r))[np.clip((K + 2)//4, 0, NA)]
    rej |= (np.minimum(K, N - K) >= 5) & (p < ALPHA)
    return rej


def thresholds(mask, r):
    """(Lmax or -1, Hmin or N+1, two-contiguous-tails?)."""
    K = np.arange(N + 1); lo = K[mask & (K < N*r)]; hi = K[mask & (K > N*r)]
    low = lo[(lo > 0)]; high = hi[(hi < N)]
    Lmax = int(lo.max()) if len(lo) else -1; Hmin = int(hi.min()) if len(hi) else N + 1
    exp = np.zeros(N + 1, bool)
    if len(low):
        exp[5:int(low.max()) + 1] = True
    if len(high):
        exp[int(high.min()):N - 4] = True
    exp[0], exp[N] = mask[0], mask[N]
    return Lmax, Hmin, bool(np.array_equal(exp, mask))


def interval_thresholds(rs):
    """Per interval [rs[i], rs[i+1]]: Lmax, Hmin; counts of non-monotone and non-contiguous cases."""
    n = len(rs) - 1; Lm = np.empty(n, np.int64); Hm = np.empty(n, np.int64); mono_bad = contig_bad = 0
    for i in range(n):
        a, b = rs[i], rs[i + 1]; mid = .5*(a + b); normal = is_normal(mid); d0 = 2.*(1. - mid)**C < ALPHA; dN = 2.*mid**C < ALPHA
        subs = [a, b] if normal else [a, a + .25*(b - a), mid, a + .75*(b - a), b]
        got = [thresholds(reject_mask(s, normal, d0, dN), s) for s in subs]
        Ls = [g[0] for g in got]; Hs = [g[1] for g in got]
        contig_bad += sum(not g[2] for g in got); mono_bad += int(any(np.diff(Ls) < 0) or any(np.diff(Hs) < 0))
        Lm[i], Hm[i] = max(Ls), min(Hs)
    return Lm, Hm, mono_bad, contig_bad


def certify_rho(rs, rho, Lm, Hm):
    """Max over intervals and grid points of the bound at one rho."""
    pmfs = [total_pmf(r, rho) for r in rs]
    point = np.array([pmf[reject_mask(r)].sum() for r, pmf in zip(rs, pmfs)])
    interval = np.array([(pmfs[i][:Lm[i] + 1].sum() if Lm[i] >= 0 else 0.) + (pmfs[i + 1][Hm[i]:].sum() if Hm[i] <= N else 0.)
                         for i in range(len(rs) - 1)])
    worst = float(max(interval.max(), point.max()))
    return {'rho': float(rho), 'sup': worst*ROUND_UP, 'argmax_r': float(rs[int(interval.argmax())]),
            'pmf_sum_maxdev': float(max(abs(p.sum() - 1.) for p in pmfs))}


def decide_rho_dom(per_rho, u_eff=U_EFF):
    """Frozen fallback .4 -> .35 -> .3 -> fail (None). Every grid rho <= rho_dom must be present, finite and <= u_eff."""
    have = {round(float(x['rho']), 2): x['sup'] for x in per_rho}
    for dom in RHO_FALLBACK:
        need = [r for r in RHO_GRID if r <= dom + 1e-12]
        if all(r in have and np.isfinite(have[r]) and 0. <= have[r] <= u_eff for r in need):
            return dom
    return None


def run_dp(n_log=N_LOG, rhos=RHO_GRID, progress=None):
    rs = r_grid(n_log); sides = [(g, *interval_thresholds(g)) for g in (rs, mirror_grid(rs))]; per = []
    mono_bad = sum(s[3] for s in sides); contig_bad = sum(s[4] for s in sides)
    for rho in rhos:
        got = [certify_rho(g, rho, Lm, Hm) for g, Lm, Hm, _, _ in sides]
        worst = max(got, key=lambda x: x['sup'])
        per.append(dict(worst, sup_low_side=got[0]['sup'], sup_high_side=got[1]['sup'], pmf_sum_maxdev=max(x['pmf_sum_maxdev'] for x in got)))
        if progress:
            progress(per[-1])
    dom = decide_rho_dom(per) if mono_bad == 0 and contig_bad == 0 else None
    return {'n_r': len(rs), 'r_lo': R_LO, 'u_eff': U_EFF, 'round_up': ROUND_UP, 'per_rho': per, 'mono_bad': mono_bad,
            'contig_bad': contig_bad, 'rho_dom': dom, 'ok': dom is not None}


# ---------------------------------------------------------------- parity

def counts_for_K():
    """One testable per-(chain, half) configuration for every K = 0..N: ones spread as evenly as possible (tau_hat = 1)."""
    K = np.arange(N + 1); cell = np.arange(2*C)
    flat = (K[:, None]//(2*C)) + (cell[None, :] < (K[:, None] % (2*C)))
    return flat.reshape(N + 1, 2, C).transpose(0, 2, 1).astype(np.int32)          # remainder goes to first halves of distinct chains


def traces_from_counts(cnt):
    h = NS//2
    return (np.arange(h)[None, None, None, :] < cnt[..., None]).reshape(len(cnt), C, NS).astype(np.float64)


def kernel_masks(r):
    """Rejection sets of the two frozen kernels at oracle r over K = 0..N, plus the number of configurations they called OOD."""
    import jax.numpy as jnp
    from scripts import g4_vec_jax as J
    cnt = counts_for_K(); rr = np.full(N + 1, r)
    cls_j, p_j = J.rule_A_from_counts(jnp.asarray(cnt), jnp.asarray(rr))
    res = V.rule_A(traces_from_counts(cnt), rr)
    with np.errstate(invalid='ignore'):
        return {'jax': p_j < ALPHA, 'numpy': res['p'] < ALPHA}, int((cls_j == 3).sum() + (res['cls'] == 3).sum())


def run_parity(rs, progress=None):
    """DP vs both kernels at every grid r. Any difference (or any OOD configuration, which would hide one) fails."""
    bad = []; n_ood = 0
    for i, r in enumerate(rs):
        dp = reject_mask(r); got, ood = kernel_masks(r); n_ood += ood
        for name, mask in got.items():
            d = np.flatnonzero(mask != dp)
            if len(d):
                bad.append({'r': float(r), 'kernel': name, 'n_diff': int(len(d)), 'first_K': d[:5].tolist()})
        if progress:
            progress(i + 1, len(rs))
    return {'n_r': len(rs), 'n_ood': n_ood, 'mismatches': bad[:50], 'n_mismatch': len(bad), 'ok': not bad and n_ood == 0}
