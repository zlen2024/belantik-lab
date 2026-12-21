"""Synthetic same-state Adam counterfactual, NOT an IB2 training driver.

No optimizer update is applied when the local engineering precheck fails.
The returned updated arrays are for a caller's small software fixture only.
"""
import copy
import numpy as np

from scripts.g4_diagnostics_terra import experimental_gradient_precheck


def _real_mapping(mapping, keys=None):
    if not isinstance(mapping, dict) or not mapping or any(not isinstance(k, str) for k in mapping):
        raise ValueError('expected nonempty string-keyed parameter mapping')
    if keys is not None and set(mapping) != set(keys):
        raise ValueError('parameter key mismatch')
    result = {}
    for key in sorted(mapping):
        raw = np.asarray(mapping[key])
        if raw.dtype != np.dtype('float64') or raw.ndim == 0 or raw.size == 0 or not np.isfinite(raw).all():
            raise ValueError('parameter leaves must be finite float64 arrays')
        result[key] = raw
    return result


_NO_REFERENCE = object()


def _check_optimizer_state(state, *, reference=_NO_REFERENCE):
    import jax
    if state is None:
        raise ValueError('missing optimizer state')
    leaves, structure = jax.tree_util.tree_flatten(state)
    if reference is not _NO_REFERENCE:
        old_leaves, old_structure = jax.tree_util.tree_flatten(reference)
        if structure != old_structure or len(leaves) != len(old_leaves):
            raise ValueError('optimizer state tree mismatch')
    for index, leaf in enumerate(leaves):
        a = np.asarray(leaf)
        if a.dtype.kind not in 'biuf' or not np.isfinite(a).all():
            raise ValueError('optimizer state must be finite real numeric')
        if reference is not _NO_REFERENCE:
            old = np.asarray(old_leaves[index])
            if a.shape != old.shape or a.dtype != old.dtype:
                raise ValueError('optimizer state leaf shape/dtype mismatch')
    def check_adam(value):
        if hasattr(value, '_fields') and {'count', 'mu', 'nu'}.issubset(value._fields):
            count = np.asarray(value.count)
            if count.ndim != 0 or count.dtype.kind not in 'iu' or int(count) < 0:
                raise ValueError('invalid Adam count')
            if any(np.any(np.asarray(x) < 0) for x in jax.tree_util.tree_leaves(value.nu)):
                raise ValueError('invalid Adam second moment')
        if isinstance(value, (tuple, list)):
            for item in value:
                check_adam(item)
        elif isinstance(value, dict):
            for item in value.values():
                check_adam(item)
    check_adam(state)


def adam_counterfactual(params, opt_state, optimizer, estimated, exact):
    """Compute two hypothetical updates from one θ/Adam state, never mutating it.

    This accepts only Optax-style pure optimizer transformations and trusts the
    optimizer and provenance of the supplied state; basic checks cannot prove
    Adam semantics. Returned
    hypothetical state is not applied, persisted or approved for training.
    """
    try:
        import jax
        import jax.numpy as jnp
        import optax
        if not bool(jax.config.read('jax_enable_x64')):
            raise ValueError('JAX x64 must already be enabled')
        p = _real_mapping(params)
        got = _real_mapping(estimated, p)
        ref = _real_mapping(exact, p)
        if any(got[k].shape != p[k].shape or ref[k].shape != p[k].shape for k in p):
            raise ValueError('gradient shape mismatch')
        _check_optimizer_state(opt_state)
        got_flat = np.concatenate([got[k].ravel() for k in p])
        ref_flat = np.concatenate([ref[k].ravel() for k in p])
        check = experimental_gradient_precheck(got_flat, ref_flat)
        if check['decision'] != 'candidate_step_pass':
            return {'decision': check['decision'], 'hypothetical_update': None, 'gradient': check}
        pj = {k: jnp.asarray(p[k]) for k in p}
        gj = {k: jnp.asarray(got[k]) for k in p}
        rj = {k: jnp.asarray(ref[k]) for k in p}
        up_g, state_g = optimizer.update(gj, copy.deepcopy(opt_state), pj)
        up_r, state_r = optimizer.update(rj, copy.deepcopy(opt_state), pj)
        _check_optimizer_state(state_g, reference=opt_state)
        _check_optimizer_state(state_r, reference=opt_state)
        ug, ur = _real_mapping(up_g, p), _real_mapping(up_r, p)
        if any(ug[k].shape != p[k].shape or ur[k].shape != p[k].shape for k in p):
            raise ValueError('optimizer update shape mismatch')
        next_g = _real_mapping(optax.apply_updates(pj, up_g), p)
        next_r = _real_mapping(optax.apply_updates(pj, up_r), p)
        distance = float(np.linalg.norm(np.concatenate([(next_g[k]-next_r[k]).ravel() for k in p])))
        if not np.isfinite(distance):
            raise ValueError('counterfactual update overflow')
        return {'decision': check['decision'], 'hypothetical_update': {
            'candidate_params': next_g, 'exact_params': next_r,
            'candidate_state': state_g, 'exact_state': state_r,
            'parameter_distance': distance}, 'gradient': check}
    except (TypeError, ValueError, OverflowError, KeyError, AttributeError):
        return {'decision': 'invalid', 'hypothetical_update': None}
