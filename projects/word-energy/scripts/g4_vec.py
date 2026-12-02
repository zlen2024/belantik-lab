"""Vectorised null-simulation kernel for the Pindaan 50a candidate rules (exploratory; NOT G4-0).
Processes a batch of simulated traces at once. Must agree with the per-trace reference (`run_r5_thrml.chain_stats` + `run_r5b_pt.stats_fc`
and scipy.stats.binomtest); tests/test_g4_vec.py checks the agreement. Pure NumPy/SciPy (runs on a laptop or in a Modal CPU container).
"""
import math
import numpy as np
from scipy.special import erfc, gammaln

C_CH, N_SMP = 32, 100; N = C_CH*N_SMP; TAU_MAX = 4.; ALPHA_STAR = 2.0e-7


def markov_batch(rng, r, rho, c=C_CH, n=N_SMP):
    """Stationary two-state chains; r, rho shape (B,). Returns float64 (B, c, n) in {0, 1}."""
    Bn = len(r); x = np.empty((Bn, c, n), dtype=np.float64); rr = r[:, None]; rh = rho[:, None]
    prev = rng.random((Bn, c)) < rr; x[:, :, 0] = prev; p11 = rr + rh*(1. - rr); p01 = rr*(1. - rh)
    for t in range(1, n):
        prev = rng.random((Bn, c)) < np.where(prev, p11, p01); x[:, :, t] = prev
    return x


def chain_stats_batch(x):
    """Vectorised `run_r5_thrml.chain_stats` + degenerate flag. x (B, C, n). Returns dict of arrays."""
    Bn, Cn, n = x.shape; m = x.mean(2); mean = m.mean(1); mvar = m.var(1, ddof=1); se = np.sqrt(mvar)/np.sqrt(Cn)
    h = n//2; sp = np.concatenate([x[:, :, :h], x[:, :, h:2*h]], axis=1); sm = sp.mean(2); W = sp.var(2, ddof=1).mean(1); Bv = h*sm.var(1, ddof=1)
    with np.errstate(divide='ignore', invalid='ignore'):
        rhat = np.where(W > 0, np.sqrt(((h - 1)/h*W + Bv/h)/W), np.where(Bv == 0, 1., np.inf))
        flat = x.reshape(Bn, -1); var = flat.var(1, ddof=1); ess = np.where(mvar > 0, var*Cn/mvar, float(Cn*n))
    ess = np.minimum(ess, float(Cn*n)); degenerate = flat.var(1) == 0
    return {'mean': mean, 'se': se, 'rhat': rhat, 'ess': ess, 'degenerate': degenerate}


def binom_two_sided_p(k, n, r):
    """Exact two-sided (method 'minlike', relative tolerance 1e-7 as scipy.stats.binomtest) for fixed integer n; k, r arrays (B,)."""
    kk = np.arange(n + 1)[None, :]; r = np.clip(r, 1e-300, 1. - 1e-16)[:, None]
    logpmf = gammaln(n + 1) - gammaln(kk + 1) - gammaln(n - kk + 1) + kk*np.log(r) + (n - kk)*np.log1p(-r)
    pmf = np.exp(logpmf); pk = np.take_along_axis(pmf, k[:, None].astype(int), axis=1)
    return np.minimum(1., np.where(pmf <= pk*(1. + 1e-7), pmf, 0.).sum(1))


def rule_A(x, r):
    """Candidate rule A on a batch. r shape (B,). Returns dict: cls (0 testable, 1 degenerate, 2 unresolved, 3 out_of_domain), p (nan when not tested)."""
    st = chain_stats_batch(x); m = st['mean']; Bn = len(m); k_pos = np.rint(m*N); minority = np.minimum(k_pos, N - k_pos)
    cls = np.zeros(Bn, dtype=np.int8); p = np.full(Bn, np.nan)
    deg = st['degenerate']; p_dir = np.where(m == 0., (1. - r)**C_CH, r**C_CH); p_deg = np.minimum(1., 2.*p_dir); lam = N*np.minimum(r, 1. - r)
    deg_unres = deg & (lam > 7.) & (p_deg >= ALPHA_STAR); cls[deg] = 1; cls[deg_unres] = 2; p[deg & ~deg_unres] = p_deg[deg & ~deg_unres]
    nondeg = ~deg; unres = nondeg & (minority < 5); cls[unres] = 2
    tau = np.maximum(1., N/np.maximum(st['ess'], 1e-300)); ood = nondeg & ~unres & (tau > TAU_MAX); cls[ood] = 3
    test = nondeg & ~unres & ~ood; n_a = N/TAU_MAX; lam_a = n_a*np.minimum(r, 1. - r)
    norm = test & (lam_a >= 20.); z = (m - r)/np.sqrt(r*(1. - r)*TAU_MAX/N); p[norm] = erfc(np.abs(z[norm])/math.sqrt(2.))
    bi = np.flatnonzero(test & (lam_a < 20.))
    if len(bi):
        K = np.rint(m[bi]*N); p[bi] = binom_two_sided_p(np.clip((K + 2)//4, 0, int(n_a)), int(round(n_a)), r[bi])   # k = floor(K/4 + 1/2): integer rule, no ties-to-even ambiguity
    return {'cls': cls, 'p': p, 'mean': m, 'tau': tau, 'minority': minority}
