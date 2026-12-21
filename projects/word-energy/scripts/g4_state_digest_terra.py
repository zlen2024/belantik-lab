"""Canonical in-memory state digest for software fixtures, not an audit proof."""
import hashlib
import json
import numpy as np


def state_digest(params, optimizer_state):
    """Hash pytree structure, path, dtype, shape and normalized little-endian bytes.

    Reproducibility is scoped to a pinned JAX/Optax version. The caller must
    obtain the actual state and preserve provenance; a hash alone cannot do so.
    """
    import jax
    import jax.numpy as jnp
    from optax._src.base import EmptyState
    from optax._src.transform import ScaleByAdamState
    def validate_nodes(node):
        if type(node) is dict:
            if any(type(k) is not str for k in node):
                raise ValueError('only string dictionary keys are supported')
            for value in node.values():
                validate_nodes(value)
        elif type(node) in (tuple, list, EmptyState, ScaleByAdamState):
            for value in node:
                validate_nodes(value)
        elif isinstance(node, (tuple, list, dict)):
            raise ValueError('unsupported container type')
        else:
            numeric_scalars = {np.bool_, np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint16,
                               np.uint32, np.uint64, np.float16, np.float32, np.float64, np.longdouble}
            if not (type(node) in (bool, int, float, np.ndarray) or type(node) in numeric_scalars or type(node) is type(jnp.asarray(0))):
                raise ValueError('unsupported leaf type')
            value = np.asarray(node)
            if value.dtype.metadata is not None:
                raise ValueError('dtype metadata is unsupported')
            if value.dtype.kind not in 'biuf' or not np.isfinite(value).all():
                raise ValueError('unsupported state node')
    if optimizer_state is None:
        raise ValueError('missing optimizer state')
    validate_nodes((params, optimizer_state))
    pairs, structure = jax.tree_util.tree_flatten_with_path((params, optimizer_state))
    if not pairs:
        raise ValueError('empty state')
    digest = hashlib.sha256()
    def add(data):
        digest.update(len(data).to_bytes(8, 'little'))
        digest.update(data)
    add(b'terra-state-v1')
    add(str(structure).encode('utf-8'))
    for path, leaf in pairs:
        value = np.asarray(leaf)
        if value.dtype.metadata is not None or value.dtype.kind not in 'biuf' or not np.isfinite(value).all():
            raise ValueError('state must contain finite real numeric leaves')
        dtype = value.dtype.newbyteorder('<')
        normalized = np.ascontiguousarray(value.astype(dtype, copy=False))
        header = {'path': jax.tree_util.keystr(path), 'dtype': dtype.str, 'shape': list(value.shape)}
        add(json.dumps(header, sort_keys=True, separators=(',', ':')).encode('utf-8'))
        add(normalized.tobytes(order='C'))
    return digest.hexdigest()
