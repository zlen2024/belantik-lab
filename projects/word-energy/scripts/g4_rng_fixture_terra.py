"""Small deterministic RNG/replay fixture; not a sampler or research run."""
import hashlib
import json
import numpy as np

_STAGE = {'iid': 2, 'sensitivity': 4}


def synthetic_counts(stage, seed, rep, step, probabilities, *, campaign, draws=3200, arm=None):
    """Caller supplies fixture probabilities; distinct SeedSequence per item.

    Returns counts plus identity/receipt. This does not cover PT, JAX, swaps or
    CF RNG. A trusted manifest must supply the expected identity to replay.
    """
    if stage not in _STAGE or any(type(x) is not int or not 0 <= x < 2**32 for x in (campaign, seed, rep, step, draws)) or draws == 0:
        raise ValueError('invalid fixture identity')
    if (stage == 'iid' and arm is not None) or (stage == 'sensitivity' and (type(arm) is not int or not 0 <= arm < 4)):
        raise ValueError('invalid stage arm')
    p = np.asarray(probabilities)
    if p.dtype.kind not in 'iuf' or p.ndim != 1 or not 0 < len(p) <= 48 or not np.isfinite(p).all() or np.any(p < 0) or np.any(p > 1):
        raise ValueError('invalid probabilities')
    p = p.astype('<f8', copy=True)
    # Fixture RNG v2 binds posterior cardinality, separating B2 and B16.
    keys = [(504, 2, campaign, len(p), _STAGE[stage], seed, rep, step, i) if arm is None else
            (504, 2, campaign, len(p), _STAGE[stage], seed, arm, rep, step, i) for i in range(len(p))]
    counts = [int(np.random.Generator(np.random.PCG64(np.random.SeedSequence(k))).binomial(draws, float(prob))) for k, prob in zip(keys, p)]
    payload = {'stage': stage, 'campaign': campaign, 'seed': seed, 'arm': arm, 'rep': rep, 'step': step, 'draws': draws,
               'probability_sha256': hashlib.sha256(p.tobytes()).hexdigest(),
               'keys': [list(k) for k in keys], 'counts': counts, 'bit_generator': 'PCG64', 'rng_schema': 2}
    encoded = json.dumps(payload, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return {'payload': payload, 'receipt_sha256': hashlib.sha256(encoded).hexdigest()}


def replay_counts(record, stage, seed, rep, step, probabilities, *, campaign, draws=3200, arm=None):
    """Recompute from independently supplied identity and probabilities."""
    try:
        expected = synthetic_counts(stage, seed, rep, step, probabilities, campaign=campaign, draws=draws, arm=arm)
        return json.dumps(record, sort_keys=True, allow_nan=False) == json.dumps(expected, sort_keys=True, allow_nan=False)
    except (ValueError, TypeError, OverflowError):
        return False
