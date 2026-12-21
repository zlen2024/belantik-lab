"""Uncalibrated synthetic same-state update check; never authorizes training."""
import numpy as np
from scripts.g4_adam_probe_terra import adam_counterfactual, _real_mapping


def update_precheck(params, opt_state, optimizer, estimated, exact):
    """Compare hypothetical Adam parameter deltas, from the same state.

    Candidate engineering margins only: 5% of exact update norm and 5% of
    each exact update coordinate, each with a 1e-3 floor. These are not
    calibrated, nor are they a trajectory or mixing test.
    """
    result = adam_counterfactual(params, opt_state, optimizer, estimated, exact)
    if result['decision'] != 'candidate_step_pass':
        return {'decision': result['decision'], 'hypothetical_update': None, 'gradient': result.get('gradient')}
    try:
        p = _real_mapping(params)
        updates = result['hypothetical_update']
        candidate = _real_mapping(updates['candidate_params'], p)
        reference = _real_mapping(updates['exact_params'], p)
        if any(candidate[k].shape != p[k].shape or reference[k].shape != p[k].shape for k in p):
            raise ValueError('parameter shape mismatch')
        ex = np.concatenate([(reference[k]-p[k]).ravel() for k in p])
        diff = np.concatenate([(candidate[k]-reference[k]).ravel() for k in p])
        exact_norm = float(np.linalg.norm(ex))
        error = float(np.linalg.norm(diff))
        limit = .05 * max(exact_norm, .001)
        coordinate_limits = .05 * np.maximum(np.abs(ex), .001)
        coordinate_error = np.abs(diff)
        max_coordinate_ratio = float(np.max(coordinate_error / coordinate_limits))
        if not np.isfinite([exact_norm, error, limit, max_coordinate_ratio]).all():
            raise ValueError('nonfinite update statistics')
        status = 'candidate_update_pass' if error <= limit and max_coordinate_ratio <= 1 else 'update_fail'
        return {'decision': status, 'update_error': error, 'exact_update_norm': exact_norm,
                'candidate_limit': limit, 'max_coordinate_ratio': max_coordinate_ratio, 'gradient': result.get('gradient'),
                'hypothetical_update': updates if status == 'candidate_update_pass' else None}
    except (ValueError, TypeError, KeyError, OverflowError):
        return {'decision': 'invalid', 'hypothetical_update': None}
