"""JAX version of the vectorised null kernel (exploratory; NOT G4-0). Same rule A as scripts/g4_vec.py, GPU-friendly.
Key observation: the cold readings are binary, so every statistic of `run_r5_thrml.chain_stats` is a function of the per-chain,
per-half counts (B, C, 2); the Markov simulation therefore only carries those counts (no (B, C, n) array is ever stored).
Validated against the NumPy kernel on identical traces by tests/test_g4_vec_jax.py (CPU backend); run on a Modal T4 for scale.
"""
import math
import numpy as np
import jax
import jax.numpy as jnp
from jax.scipy.special import erfc, gammaln

jax.config.update('jax_enable_x64', True)
C_CH, N_SMP = 32, 100; N = C_CH*N_SMP; H = N_SMP//2; TAU_MAX = 4.; ALPHA_STAR = 2.0e-7; N_A = N/TAU_MAX


def sim_counts(key, r, rho):
    """Stationary two-state chains (marginal r, lag-1 autocorrelation rho); r, rho (B,). Returns int32 counts (B, C, 2): ones in each half of each chain."""
    Bn = r.shape[0]; k0, k1 = jax.random.split(key); prev = jax.random.uniform(k0, (Bn, C_CH)) < r[:, None]
    cnt = jnp.zeros((Bn, C_CH, 2), jnp.int32).at[:, :, 0].add(prev.astype(jnp.int32)); p11 = (r + rho*(1. - r))[:, None]; p01 = (r*(1. - rho))[:, None]

    def step(carry, inp):
        prev, cnt = carry; k, t = inp
        x = jax.random.uniform(k, (Bn, C_CH)) < jnp.where(prev, p11, p01); half = (t >= H).astype(jnp.int32)
        cnt = cnt + x[..., None].astype(jnp.int32)*jnp.stack([1 - half, half])
        return (x, cnt), None
    (_, cnt), _ = jax.lax.scan(step, (prev, cnt), (jax.random.split(k1, N_SMP - 1), jnp.arange(1, N_SMP)))
    return cnt


def stats_from_counts(cnt):
    """chain_stats + degenerate flag from per-(chain, half) counts of ones (B, C, 2)."""
    k_c = cnt.sum(2).astype(jnp.float64); K = k_c.sum(1); mean = K/N; m_c = k_c/N_SMP; mvar = jnp.var(m_c, axis=1, ddof=1); se = jnp.sqrt(mvar)/jnp.sqrt(float(C_CH))
    ks = cnt.reshape(cnt.shape[0], -1).astype(jnp.float64); sm = ks/H; W = ((ks - ks**2/H)/(H - 1)).mean(1); Bv = H*jnp.var(sm, axis=1, ddof=1)
    rhat = jnp.where(W > 0, jnp.sqrt(((H - 1)/H*W + Bv/H)/jnp.where(W > 0, W, 1.)), jnp.where(Bv == 0, 1., jnp.inf))
    var = (K - K**2/N)/(N - 1); ess = jnp.minimum(jnp.where(mvar > 0, var*C_CH/jnp.where(mvar > 0, mvar, 1.), float(N)), float(N))
    return {'mean': mean, 'se': se, 'rhat': rhat, 'ess': ess, 'degenerate': (K == 0) | (K == N)}


def rule_A_core(cnt, r):
    """Rule A without the binomial branch. Returns cls (0 testable, 1 degenerate, 2 unresolved, 3 out_of_domain), p (nan if binomial needed or untested), need_binom mask, k."""
    st = stats_from_counts(cnt); m = st['mean']; k_pos = jnp.rint(m*N); minority = jnp.minimum(k_pos, N - k_pos); deg = st['degenerate']
    p_dir = jnp.where(m == 0., (1. - r)**C_CH, r**C_CH); p_deg = jnp.minimum(1., 2.*p_dir); lam = N*jnp.minimum(r, 1. - r)
    deg_unres = deg & (lam > 7.) & (p_deg >= ALPHA_STAR); nondeg = ~deg; unres = nondeg & (minority < 5)
    tau = jnp.maximum(1., N/jnp.maximum(st['ess'], 1e-300)); ood = nondeg & ~unres & (tau > TAU_MAX); test = nondeg & ~unres & ~ood
    cls = jnp.where(deg_unres | unres, 2, jnp.where(deg, 1, jnp.where(ood, 3, 0))).astype(jnp.int8)
    lam_a = N_A*jnp.minimum(r, 1. - r); norm = test & (lam_a >= 20.); z = (m - r)/jnp.sqrt(r*(1. - r)*TAU_MAX/N)
    p = jnp.where(deg & ~deg_unres, p_deg, jnp.where(norm, erfc(jnp.abs(z)/math.sqrt(2.)), jnp.nan))
    need = test & (lam_a < 20.); k = jnp.clip((jnp.rint(m*N) + 2)//4, 0, int(N_A))   # k = floor(K/4 + 1/2)
    return cls, p, need, k, st


def binom_two_sided_p(k, r, n=int(N_A)):
    """Exact two-sided minlike p (as scipy.stats.binomtest) for fixed n; k, r (B,)."""
    kk = jnp.arange(n + 1)[None, :].astype(jnp.float64); r = jnp.clip(r, 1e-300, 1. - 1e-16)[:, None]
    logpmf = gammaln(n + 1.) - gammaln(kk + 1.) - gammaln(n - kk + 1.) + kk*jnp.log(r) + (n - kk)*jnp.log1p(-r); pmf = jnp.exp(logpmf)
    pk = jnp.take_along_axis(pmf, k[:, None].astype(jnp.int32), axis=1)
    return jnp.minimum(1., jnp.where(pmf <= pk*(1. + 1e-7), pmf, 0.).sum(1))


_core = jax.jit(rule_A_core); _binom = jax.jit(binom_two_sided_p); _sim = jax.jit(sim_counts)


def rule_A_from_counts(cnt, r, pad=4096):
    """Full rule A (adds the binomial branch on the compacted subset). Returns numpy arrays cls, p."""
    cls, p, need, k, _ = _core(cnt, r); cls = np.asarray(cls); p = np.array(p); need = np.asarray(need); idx = np.flatnonzero(need)
    if len(idx):
        m = max(pad, 1 << (len(idx) - 1).bit_length())   # power-of-two bucket: few distinct shapes, so few recompiles
        ii = np.concatenate([idx, np.full(m - len(idx), idx[0])]); out = np.asarray(_binom(jnp.asarray(np.asarray(k)[ii]), jnp.asarray(np.asarray(r)[ii])))
        p[idx] = out[:len(idx)]
    return cls, p


def null_cell(key, r_value, rho_value, n_tests, alphas, chunk=200_000):
    """Count rejections p < alpha for one (r, rho) stratum; also class counts. r_value may be an array of length n_tests (mixture) or a scalar."""
    # Terra: preserve the identity of every mixture draw, including the last
    # short chunk. Padding must not contribute to the returned counts.
    if (isinstance(n_tests, (bool, np.bool_)) or not isinstance(n_tests, (int, np.integer))
            or n_tests <= 0 or isinstance(chunk, (bool, np.bool_))
            or not isinstance(chunk, (int, np.integer)) or chunk <= 0):
        raise ValueError('n_tests and chunk must be positive integers')
    raw_r = np.asarray(r_value, dtype=np.float64)
    if raw_r.ndim not in (0, 1) or (raw_r.ndim == 1 and len(raw_r) != n_tests):
        raise ValueError('r_value must be a scalar or a vector of length n_tests')
    if not np.isfinite(raw_r).all() or np.any((raw_r <= 0) | (raw_r >= 1)):
        raise ValueError('r_value must be finite and strictly between 0 and 1')
    if not np.isscalar(rho_value) or not np.isfinite(rho_value) or not 0 <= rho_value < 1:
        raise ValueError('rho_value must be a finite scalar in [0, 1)')
    alpha_values = np.asarray(alphas, dtype=np.float64)
    if alpha_values.ndim != 1 or not len(alpha_values) or not np.isfinite(alpha_values).all() or np.any((alpha_values <= 0) | (alpha_values >= 1)):
        raise ValueError('alphas must be a nonempty finite vector in (0, 1)')
    counts = np.zeros(len(alpha_values), dtype=np.int64); cls_n = np.zeros(4, dtype=np.int64); done = 0; i = 0
    while done < n_tests:
        b = min(chunk, n_tests - done); k = jax.random.fold_in(key, i)
        if raw_r.ndim == 0:
            r = jnp.full((chunk,), float(raw_r))
        else:
            current = raw_r[done:done + b]
            r = jnp.asarray(np.pad(current, (0, chunk - b), mode='edge'))
        rho = jnp.full((chunk,), float(rho_value)); cnt = _sim(k, r, rho); cls, p = rule_A_from_counts(cnt, r)
        cls, p = cls[:b], p[:b]; cls_n += np.bincount(cls, minlength=4); tested = ~np.isnan(p)
        counts += np.array([int(((p < a) & tested).sum()) for a in alpha_values]); done += b; i += 1
    return counts, cls_n
