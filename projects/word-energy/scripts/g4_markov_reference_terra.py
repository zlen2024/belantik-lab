"""Terra's finite known-parameter Markov count reference, not a PT+CF test.

All probabilities are calculated in binary64. The model assumes stationary
independent chains and a fixed known rho; no claims about adaptive or unknown
autocorrelation, training, thermodynamic hardware, or conditional selection.
"""
import math
import numpy as np


def count_pmf(r, rho, chains=32, draws=100):
    """Numerical PMF for total ones of independent stationary two-state chains."""
    if (np.asarray(r).ndim != 0 or np.asarray(rho).ndim != 0
            or np.asarray(r).dtype.kind not in 'iuf' or np.asarray(rho).dtype.kind not in 'iuf'):
        raise ValueError('r and rho must be real numeric scalars')
    r, rho = float(r), float(rho)
    if (not np.isfinite(r) or not np.isfinite(rho) or not 0 < r < 1
            or not 0 <= rho < 1):
        raise ValueError('require finite 0 < r < 1 and 0 <= rho < 1')
    for value in (chains, draws):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value <= 0:
            raise ValueError('chains and draws must be positive integers')
    # Convert before multiplying: NumPy integer multiplication can overflow.
    chains, draws = int(chains), int(draws)
    if chains * draws > 3200:
        raise ValueError('reference supports at most 3200 readings')
    p01 = r * (1 - rho)
    p11 = r + rho * (1 - r)
    p10 = (1 - r) * (1 - rho)
    zero = np.zeros(draws + 1, dtype=np.float64)
    one = np.zeros(draws + 1, dtype=np.float64)
    zero[0], one[1] = 1-r, r
    for _ in range(draws - 1):
        new_zero = (1-p01)*zero + p10*one
        new_one = np.zeros_like(one)
        new_one[1:] = (p01*zero + p11*one)[:-1]
        zero, one = new_zero, new_one
    chain_pmf = zero + one
    total = np.array([1.0])
    for _ in range(chains):
        total = np.convolve(total, chain_pmf)
    if not np.isfinite(total).all() or np.any(total < 0) or abs(math.fsum(total) - 1.0) > 1e-10:
        raise ArithmeticError('probability computation lost normalization')
    return total


def equal_tail_p(count, pmf):
    """Two-sided p for a specified count PMF; not conditional on any guard."""
    raw = np.asarray(pmf)
    if raw.dtype.kind not in 'iuf':
        raise ValueError('pmf must have a real numeric dtype')
    p = np.asarray(raw, dtype=np.float64)
    if (p.ndim != 1 or len(p) < 2 or not np.isfinite(p).all() or np.any(p < 0)
            or abs(math.fsum(p) - 1.0) > 1e-10):
        raise ValueError('pmf must be a finite normalized probability vector')
    if isinstance(count, (bool, np.bool_)) or not isinstance(count, (int, np.integer)) or not 0 <= count < len(p):
        raise ValueError('count is outside the pmf support')
    return min(1.0, 2*min(math.fsum(p[:count+1]), math.fsum(p[count:])))
