"""Terra's exploratory G4 posterior diagnostics; no p-values or pass verdicts.

An exact oracle is required. This module does not certify mixing, provide a
training gate, or claim validity for k>2 or a physical device.
"""
import numpy as np

from scripts.g4_vec import chain_stats_batch


def _real_array(value, name, *, allow_bool=False):
    """Reject complex, object and string inputs before any float conversion."""
    raw = np.asarray(value)
    allowed = 'biuf' if allow_bool else 'iuf'
    if raw.dtype.kind not in allowed:
        raise ValueError(f'{name} must have a real numeric dtype')
    return np.asarray(raw, dtype=np.float64)


def posterior_diagnostics(readings, oracle):
    """Describe B binary 32x100 traces against B exact oracle probabilities."""
    x = _real_array(readings, 'readings', allow_bool=True)
    r = _real_array(oracle, 'oracle')
    if x.ndim != 3 or x.shape[1:] != (32, 100) or x.shape[0] == 0:
        raise ValueError('readings must have shape (B, 32, 100), B > 0')
    if not np.isfinite(x).all() or not np.isin(x, (0, 1)).all():
        raise ValueError('readings must be finite binary values')
    if r.shape != (x.shape[0],) or not np.isfinite(r).all() or np.any((r < 0) | (r > 1)):
        raise ValueError('oracle must have shape (B,) with values in [0, 1]')
    st = chain_stats_batch(x.astype(np.float64))
    if not np.isfinite(st['mean']).all() or not np.isfinite(st['ess']).all() or np.any(st['ess'] <= 0):
        raise ValueError('invalid diagnostic statistics')
    n = 3200
    minority = np.minimum(np.rint(st['mean'] * n), n - np.rint(st['mean'] * n)).astype(np.int64)
    tau = np.maximum(1.0, n / st['ess'])
    return {'mean': st['mean'], 'oracle': r, 'signed_error': st['mean'] - r,
            'minority': minority, 'degenerate': st['degenerate'],
            'low_minority': minority < 5, 'tau_hat': tau,
            'high_tau': tau > 4, 'rhat': st['rhat'], 'ess': st['ess'],
            'scope': 'exploratory diagnostics; no statistical pass or mixing guarantee'}


def serializable_diagnostics(result):
    """Serialize a diagnostic batch without emitting nonstandard JSON numbers.

    Infinite R-hat is explicitly unavailable, not silently replaced with a
    passing value. Flags overlap and must be counted by boolean union.
    """
    names = ('mean', 'oracle', 'signed_error', 'minority', 'degenerate',
             'low_minority', 'tau_hat', 'high_tau', 'ess')
    out = {name: np.asarray(result[name]).tolist() for name in names}
    rhat = np.asarray(result['rhat'], dtype=np.float64)
    if np.isnan(rhat).any():
        raise ValueError('NaN R-hat cannot be serialized')
    # A degenerate trace gets R-hat=1 by convention; it is not evidence.
    available = np.isfinite(rhat) & ~np.asarray(result['degenerate'], dtype=bool)
    out['rhat'] = [float(x) if ok else None for x, ok in zip(rhat, available)]
    out['rhat_available'] = available.tolist()
    out['issue_union'] = (np.asarray(result['degenerate'], dtype=bool)
                          | np.asarray(result['low_minority'], dtype=bool)
                          | np.asarray(result['high_tau'], dtype=bool)
                          | ~np.isfinite(rhat)).tolist()
    out['scope'] = result['scope']
    return out


def gradient_error(estimated, exact):
    """Return exact-reference gradient errors; do not assign a gate threshold.

    Arrays must represent the same parameters at the same theta/minibatch.
    Optimizer and clipping effects require a separate check.
    """
    got = _real_array(estimated, 'estimated')
    ref = _real_array(exact, 'exact')
    if got.ndim == 0 or got.shape != ref.shape or got.size == 0:
        raise ValueError('gradient shapes must be identical, non-scalar and nonempty')
    if not np.isfinite(got).all() or not np.isfinite(ref).all():
        raise ValueError('gradients must be finite')
    diff = float(np.linalg.norm(got.ravel() - ref.ravel()))
    ref_norm = float(np.linalg.norm(ref.ravel()))
    got_norm = float(np.linalg.norm(got.ravel()))
    if not np.isfinite([diff, ref_norm, got_norm]).all():
        raise ValueError('gradient norms overflow')
    cosine = None if ref_norm == 0 or got_norm == 0 else float(np.dot(got.ravel() / got_norm, ref.ravel() / ref_norm))
    return {'absolute_error': diff, 'reference_norm': ref_norm,
            'candidate_norm': got_norm, 'cosine': cosine,
            'scope': 'same-theta gradient measurement; no gate or optimizer guarantee'}


def experimental_gradient_precheck(estimated, exact):
    """Fixed engineering candidate only: never invokes an optimizer.

    Thresholds are prospective design values, not calibrated or authorized
    training criteria. Invalid inputs fail closed without a numeric verdict.
    """
    try:
        result = gradient_error(estimated, exact)
    except (TypeError, ValueError, OverflowError):
        return {'decision': 'invalid', 'scope': 'experimental CPU fixture only'}
    limit = 0.05 * max(result['reference_norm'], 1e-3)
    bad_error = result['absolute_error'] > limit
    needs_cosine = result['reference_norm'] >= 1e-3
    bad_cosine = needs_cosine and (result['cosine'] is None or result['cosine'] < .99)
    return {**result, 'decision': 'gradient_fail' if (bad_error or bad_cosine) else 'candidate_step_pass',
            'error_limit': limit, 'cosine_required': needs_cosine,
            'scope': 'unvalidated engineering fixture; not a training approval'}
