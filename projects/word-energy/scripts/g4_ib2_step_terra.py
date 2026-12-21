"""In-memory IB2 one-step software probe. Not a G4 driver or training tool.

Inputs, posterior estimates and optimiser states are caller-supplied. No data,
cloud, randomness, persistence, or implicit checkpoint reconstruction occurs.
"""
import numpy as np
import copy
from scripts.g4_guarded_step_terra import guarded_step
from scripts.g4_adam_probe_terra import _real_mapping


def compare_ib2_step(host, params, state, optimizer, ws, us, coeff, estimates):
    """Compare actual IB2 gradients at one state; return only hypothetical pair.

    Input provenance, replay, exact companion trajectory and calibration are
    deliberately not provided here. A pass is not approval to train.
    """
    try:
        params = _real_mapping(params)
        if set(params) != {'a', 'kappa', 'pi', 'b', 'biases', 'internal'}:
            raise ValueError('invalid IB2 parameter keys')
        centers = params['a'].shape[0]; vocab = params['b'].shape[0]
        if (params['a'].shape != (centers, 6) or params['kappa'].shape != (centers, 6)
                or params['pi'].shape != (centers,) or params['b'].shape != (vocab,)
                or params['biases'].shape != (vocab, 6) or params['internal'].shape != (vocab, 15)):
            raise ValueError('inconsistent IB2 parameter shapes')
        ws = np.asarray(ws).copy()
        us = np.asarray(us).copy()
        coeff = np.asarray(coeff).copy()
        estimates = np.asarray(estimates).copy()
        if (ws.ndim != 1 or not len(ws) or ws.dtype.kind not in 'iu' or us.ndim != 2
                or us.shape != (len(ws), 4) or us.dtype.kind not in 'iu' or len(ws) % 3 != 0
                or coeff.shape != ws.shape or coeff.dtype.kind not in 'iuf'
                or estimates.shape != ws.shape or estimates.dtype.kind not in 'iuf'
                or not np.isfinite(coeff).all() or not np.isfinite(estimates).all()
                or np.any(estimates < 0) or np.any(estimates > 1)):
            raise ValueError('malformed batch or posterior estimates')
        if np.any(ws < 0) or np.any(ws >= len(params['a'])) or np.any(us < -1) or np.any(us >= len(params['b'])):
            raise ValueError('batch indices out of range')
        n = len(ws)//3
        if not np.array_equal(coeff, np.tile(np.array([-1./n, .5/n, .5/n]), n)):
            raise ValueError('unexpected coefficient schedule')
        for i in range(0, len(ws), 3):
            a, b = us[i, :2]
            if (a < 0 or b < 0 or not np.array_equal(ws[i:i+3], np.repeat(ws[i], 3))
                    or not np.array_equal(us[i], [a, b, -1, -1])
                    or not np.array_equal(us[i+1], [b, -1, -1, -1])
                    or not np.array_equal(us[i+2], [a, -1, -1, -1])):
                raise ValueError('invalid ordered full/LOO batch')
        oracle = np.asarray(host.r_exact(copy.deepcopy(params), ws.copy(), us.copy())).copy()
        if oracle.dtype.kind not in 'iuf' or oracle.shape != ws.shape or not np.isfinite(oracle).all() or np.any(oracle < 0) or np.any(oracle > 1):
            raise ValueError('invalid oracle')
        exact = {k: v.copy() for k, v in _real_mapping(host.grad(copy.deepcopy(params), ws.copy(), us.copy(), oracle.copy(), coeff.copy()), params).items()}
        estimated = {k: v.copy() for k, v in _real_mapping(host.grad(copy.deepcopy(params), ws.copy(), us.copy(), estimates.copy(), coeff.copy()), params).items()}
        result = guarded_step(params, state, optimizer, estimated, exact)
        result['oracle'] = oracle.copy()
        result['scope'] = 'one-step IB2 software probe; no training approval'
        return result
    except (ValueError, TypeError, KeyError, OverflowError, IndexError, AttributeError):
        return {'decision': 'invalid', 'next_pair': None}
