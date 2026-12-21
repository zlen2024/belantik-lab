"""Terra's synthetic end-to-end pre-update fixture; not an IB2 trainer.

This is a deliberately small deterministic software check. The update here is
plain subtraction, not Adam, and is not evidence for sampler mixing or G4-1.
"""
import hashlib
import json
import numpy as np

from scripts.g4_diagnostics_terra import experimental_gradient_precheck
from scripts.g4_integrity_terra import validate_trajectory_records


def _state_sha(state):
    raw = np.asarray(state)
    if raw.dtype.kind not in 'iuf' or raw.ndim != 1 or not np.isfinite(raw).all():
        raise ValueError('state must be a finite real vector')
    x = np.asarray(raw, dtype='<f8')
    return hashlib.sha256(x.tobytes()).hexdigest()


def synthetic_trajectory(initial, gradients, *, code_sha, data_sha, seed=17, lr=.1):
    """Run finite synthetic arrays, stopping before update if gradient fails."""
    initial = np.asarray(initial)
    if initial.dtype.kind not in 'iuf' or initial.ndim != 1 or not np.isfinite(initial).all():
        raise ValueError('initial must be a finite real vector')
    raw_lr = np.asarray(lr)
    if raw_lr.ndim != 0 or raw_lr.dtype.kind not in 'iuf':
        raise ValueError('learning rate must be a real numeric scalar')
    lr = float(raw_lr)
    if not isinstance(gradients, list) or not gradients or not np.isfinite(lr) or not 0 < lr < 1:
        raise ValueError('invalid fixture schedule')
    state = np.asarray(initial, dtype=np.float64).copy()
    records = []
    for step, pair in enumerate(gradients):
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            return {'status': 'invalid', 'records': records}
        got, exact = pair
        precheck = experimental_gradient_precheck(got, exact)
        if precheck['decision'] == 'invalid' or np.asarray(got).shape != state.shape:
            return {'status': 'invalid', 'records': records}
        before = _state_sha(state)
        decision = precheck['decision']
        if decision == 'candidate_step_pass':
            new_state = state - lr*np.asarray(got, dtype=np.float64)
            if not np.isfinite(new_state).all():
                return {'status': 'invalid', 'records': records}
            state = new_state
        records.append({'seed': seed, 'step': step, 'code_sha256': code_sha,
                        'data_sha256': data_sha, 'decision': decision,
                        'did_update': decision == 'candidate_step_pass',
                        'posterior_ids': list(range(48)),
                        'absolute_error': precheck['absolute_error'],
                        'state_before_sha256': before, 'state_after_sha256': _state_sha(state)})
        if decision != 'candidate_step_pass':
            break
    status = validate_trajectory_records(records, seed=seed, code_sha=code_sha,
                                         data_sha=data_sha, max_steps=len(gradients))
    return {'status': status, 'records': records, 'final_state': state.tolist(),
            'scope': 'synthetic subtraction fixture; not IB2, Adam or training approval'}


def verify_fixture_replay(result, initial, gradients, *, code_sha, data_sha, seed=17, lr=.1):
    """Derive decisions/state anew from trusted fixture inputs and compare bytes."""
    try:
        expected = synthetic_trajectory(initial, gradients, code_sha=code_sha, data_sha=data_sha, seed=seed, lr=lr)
        if expected['status'] == 'invalid':
            return False
        return json.dumps(result, sort_keys=True, allow_nan=False) == json.dumps(expected, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError, OverflowError):
        return False
