"""Synthetic fixture manifest candidate, not a frozen research preregistration.

File list is selective; it does not prove a complete dependency closure.
"""
import hashlib
from pathlib import Path
import jax
import jaxlib
import numpy as np
import optax
from scripts.g4_atomic_fixture_terra import _encode
from scripts.g4_ib2_trajectory_fixture_terra import _synthetic_batch

ROOT = Path(__file__).resolve().parents[1]
FILES = ('scripts/g4_manifest_fixture_terra.py', 'scripts/g4_iid_aggregate_terra.py',
         'scripts/g4_ib2_trajectory_fixture_terra.py', 'scripts/g4_ib2_step_terra.py',
         'scripts/g4_guarded_step_terra.py', 'scripts/g4_update_probe_terra.py',
         'scripts/g4_adam_probe_terra.py', 'scripts/g4_diagnostics_terra.py',
         'scripts/g4_state_digest_terra.py', 'scripts/g4_rng_fixture_terra.py',
         'scripts/g4_atomic_fixture_terra.py', 'scripts/run_p38.py',
         'word_energy/ising_selector_b.py', 'word_energy/star_posterior.py',
         'word_energy/spin_capacity_lexical.py', 'word_energy/ising/exact_training.py')


def build_manifest(campaign):
    if type(campaign) is not int or not 0 <= campaign < 2**32:
        raise ValueError('invalid campaign')
    if not bool(jax.config.read('jax_enable_x64')):
        raise ValueError('fixture requires x64 enabled before manifest creation')
    centers, cues = _synthetic_batch(16)
    batch = hashlib.sha256(centers.astype('<i8').tobytes() + cues.astype('<i8').tobytes()).hexdigest()
    return {'schema': 'terra-fixture-v1', 'campaign': campaign, 'seeds': [17, 29, 43],
            'replicates': 80, 'steps': 8, 'batch_size': 16, 'rng_schema': 2,
            'initial_state': 'synthetic freshly initialized Adam', 'batch_sha256': batch,
            'backend': jax.default_backend(), 'x64': bool(jax.config.read('jax_enable_x64')),
            'jax': jax.__version__, 'jaxlib': jaxlib.__version__, 'numpy': np.__version__, 'optax': optax.__version__,
            'files': {name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in FILES}}


def manifest_digest(manifest):
    return hashlib.sha256(_encode(manifest)).hexdigest()


def manifest_matches(manifest, campaign):
    """Current environment/source equality, not evidence of pre-registration."""
    try:
        return _encode(manifest) == _encode(build_manifest(campaign))
    except (ValueError, TypeError, OSError, OverflowError, RecursionError):
        return False
