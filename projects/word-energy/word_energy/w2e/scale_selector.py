"""Exact six-leaf modules with one latent selector per word and block."""
import itertools

import numpy as np

from word_energy.w2e.scale_independent import LAMBDA, SPINS, pair_score

BLOCKS, LEAVES = 21, 6
VISIBLE = BLOCKS * LEAVES
PARAMETERS = SPINS + VISIBLE + BLOCKS


def unpack(row):
    shape = row.shape[:-1] + (BLOCKS, LEAVES)
    return row[..., :VISIBLE].reshape(shape), row[..., SPINS:SPINS+VISIBLE].reshape(shape), row[..., SPINS+VISIBLE:]


def score(left, right, lam):
    """Exact pair log partition ratio, summing four selector configurations per block."""
    import jax
    import jax.numpy as jnp

    def conditional(row):
        h, j, a = unpack(row)
        sign = jnp.asarray([-1, 1], dtype=row.dtype)
        effective = h[..., None, :, :] + sign[:, None, None] * j[..., None, :, :]
        norm = sign[:, None] * a[..., None, :] + jnp.logaddexp(effective, -effective).sum(axis=-1)
        return jnp.tanh(effective), jax.nn.log_softmax(norm, axis=-2)

    u, lu = conditional(left)
    v, lv = conditional(right)
    log_ratio = jnp.log1p(
        jnp.tanh(lam[:VISIBLE]).reshape(BLOCKS, LEAVES) * u[..., :, None, :, :] * v[..., None, :, :, :]
    ).sum(axis=-1)
    block_scores = jax.scipy.special.logsumexp(log_ratio + lu[..., :, None, :] + lv[..., None, :, :], axis=(-3, -2))
    return block_scores.sum(axis=-1) + pair_score(left[..., VISIBLE:SPINS], right[..., VISIBLE:SPINS], lam[VISIBLE:])


def visible_sqrt(row, block):
    """Square-root probability over the 64 visible leaf states with the selector marginalized."""
    from scipy.special import logsumexp

    h, j, a = unpack(row)
    spins = np.array(list(itertools.product((-1., 1.), repeat=LEAVES)), dtype=row.dtype)
    energy = h[..., block, :] @ spins.T
    selector = j[..., block, :] @ spins.T + a[..., block, None]
    weights = energy + np.logaddexp(selector, -selector)
    return np.exp(.5 * (weights - logsumexp(weights, axis=-1, keepdims=True)))


def similarity(rows, anchor_ids):
    """Log Bhattacharyya over visible leaves. Selector states are marginalized."""
    scores = np.zeros((len(anchor_ids), len(rows)), dtype=np.float64)
    for block in range(BLOCKS):
        s = visible_sqrt(rows, block)
        scores += np.log(np.maximum(s[anchor_ids] @ s.T, 1e-30))
    h = rows[:, VISIBLE:SPINS].astype(np.float64)
    a = h[anchor_ids, None, :]
    return scores + (np.logaddexp((a+h)/2, -(a+h)/2) - .5*np.logaddexp(a, -a)
                     - .5*np.logaddexp(h, -h)).sum(axis=-1)


def verify():
    from scipy.special import logsumexp

    rng = np.random.default_rng(104)
    fields = rng.normal(0, .3, (7, SPINS))
    params = np.zeros((7, PARAMETERS))
    params[:, :SPINS] = fields
    params[:, SPINS + VISIBLE:] = rng.normal(0, .4, (7, BLOCKS))
    expected = np.asarray(pair_score(fields[:, None], fields, LAMBDA.astype(np.float64)))
    parity = float(np.max(np.abs(np.asarray(score(params[:, None], params, LAMBDA.astype(np.float64))) - expected)))
    np.testing.assert_allclose(parity, 0, atol=1e-10)
    a = fields[:, None]
    reference = (np.logaddexp((a+fields)/2, -(a+fields)/2) - .5*np.logaddexp(a, -a)
                 - .5*np.logaddexp(fields, -fields)).sum(axis=-1)
    np.testing.assert_allclose(similarity(params, np.arange(7)), reference, atol=1e-10)
    params[:, SPINS:SPINS+VISIBLE] = rng.normal(0, .2, (7, VISIBLE))
    left, right = params[0], params[1]
    states = np.array(list(itertools.product((-1., 1.), repeat=7)))
    leaves, selector = states[:, :6], states[:, -1]

    def energies(row, block):
        h, j, a = unpack(row)
        return leaves @ h[block] + selector * (leaves @ j[block] + a[block])

    total = 0
    lam = LAMBDA.astype(np.float64)
    for i in range(BLOCKS):
        x, y = energies(left, i), energies(right, i)
        coupling = (leaves * lam[i*LEAVES:(i+1)*LEAVES]) @ leaves.T
        total += logsumexp(x[:, None] + y + coupling) - logsumexp(x) - logsumexp(y)
    total -= np.log(np.cosh(lam[:VISIBLE])).sum()
    total += float(pair_score(left[VISIBLE:SPINS], right[VISIBLE:SPINS], lam[VISIBLE:]))
    brute_error = abs(float(score(left, right, lam)) - total)
    np.testing.assert_allclose(brute_error, 0, atol=1e-10)
    return {"zero_coupling_error": parity, "nonzero_enumeration_error": brute_error}
