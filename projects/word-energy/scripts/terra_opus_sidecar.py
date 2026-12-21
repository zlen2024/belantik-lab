"""Descriptive same-state optimizer probe for a possible future G4 study.

No G4-0 module imports this file. It does not train, change a checkpoint,
write an artifact, or make a pass/fail decision about the frozen protocol.
The caller must supply gradients evaluated on the same parameters and batch.
"""
import copy
import numpy as np
from scripts.g4_adam_probe_terra import _real_mapping, _check_optimizer_state
from scripts.g4_state_digest_terra import state_digest


def _stable_norm(vector):
    scale = float(np.max(np.abs(vector)))
    return 0. if scale == 0 else scale * float(np.linalg.norm(vector / scale))


def _unit(vector):
    scale = float(np.max(np.abs(vector)))
    if scale == 0:
        return None
    scaled = vector / scale
    return scaled / np.linalg.norm(scaled)


def measure_same_state(params, state, optimizer, exact_gradient, sample_gradient):
    """Compare two hypothetical optimizer updates without returning updated state.

    This reports descriptive differences only. The function trusts the supplied
    pure Optax transformation, gradient provenance and optimizer configuration.
    """
    try:
        import jax
        import jax.numpy as jnp
        import optax
        if not bool(jax.config.read('jax_enable_x64')):
            raise ValueError('x64 required')
        p = {k: v.copy() for k, v in _real_mapping(params).items()}
        exact = {k: v.copy() for k, v in _real_mapping(exact_gradient, p).items()}
        sample = {k: v.copy() for k, v in _real_mapping(sample_gradient, p).items()}
        if any(exact[k].shape != p[k].shape or sample[k].shape != p[k].shape for k in p):
            raise ValueError('gradient shape mismatch')
        before = state_digest(params, state)
        _check_optimizer_state(state)
        pjax = {k: jnp.asarray(v) for k, v in p.items()}
        eg = {k: jnp.asarray(v.copy()) for k, v in exact.items()}
        sg = {k: jnp.asarray(v.copy()) for k, v in sample.items()}
        exact_update, exact_state = optimizer.update(eg, copy.deepcopy(state), copy.deepcopy(pjax))
        eu = {k: v.copy() for k, v in _real_mapping(exact_update, p).items()}
        _check_optimizer_state(copy.deepcopy(exact_state), reference=state)
        sample_update, sample_state = optimizer.update(sg, copy.deepcopy(state), copy.deepcopy(pjax))
        _check_optimizer_state(sample_state, reference=state)
        su = {k: v.copy() for k, v in _real_mapping(sample_update, p).items()}
        if any(eu[k].shape != p[k].shape or su[k].shape != p[k].shape for k in p):
            raise ValueError('optimizer update shape mismatch')
        pe = _real_mapping(optax.apply_updates(pjax, {k: jnp.asarray(v) for k, v in eu.items()}), p)
        ps = _real_mapping(optax.apply_updates(pjax, {k: jnp.asarray(v) for k, v in su.items()}), p)
        flat_e = np.concatenate([(pe[k] - p[k]).ravel() for k in p])
        flat_s = np.concatenate([(ps[k] - p[k]).ravel() for k in p])
        diff = np.concatenate([(ps[k] - pe[k]).ravel() for k in p])
        norm = _stable_norm(diff); largest = float(np.max(np.abs(diff)))
        if not np.isfinite([norm, largest]).all() or state_digest(params, state) != before:
            raise ValueError('nonfinite measurement or input mutated')
        grad_e = np.concatenate([exact[k].ravel() for k in p]); grad_s = np.concatenate([sample[k].ravel() for k in p])
        ref_norm, got_norm = _stable_norm(grad_e), _stable_norm(grad_s)
        grad_error = _stable_norm(grad_s - grad_e)
        if not np.isfinite([ref_norm, got_norm, grad_error]).all():
            raise ValueError('nonfinite gradient measurement')
        u_e, u_s = _unit(grad_e), _unit(grad_s)
        cosine = None if u_e is None or u_s is None else float(np.clip(np.dot(u_s, u_e), -1., 1.))
        grad = {'absolute_error': grad_error, 'reference_norm': ref_norm, 'candidate_norm': got_norm,
                'cosine': cosine,
                'scope': 'same-theta gradient measurement; no gate or optimizer guarantee'}
        return {'status': 'measured', 'gradient': grad, 'update_l2_difference': norm,
                'update_max_coordinate_difference': largest,
                'update_sign_reversals': int(np.count_nonzero((flat_e != 0) & (flat_s != 0) & (np.signbit(flat_e) != np.signbit(flat_s)))),
                'state_before_sha256': before,
                'scope': 'descriptive same-state fixture; no G4-0 verdict or calibration'}
    except (ValueError, TypeError, AttributeError, KeyError, OverflowError, FloatingPointError):
        return {'status': 'invalid', 'scope': 'descriptive same-state fixture'}
