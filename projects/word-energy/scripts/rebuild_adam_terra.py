"""Controlled P38 Adam-state reconstruction. NEVER run without authorization.

This repeats 500 optimizer updates, reads only explicitly named pw4 members, and
fails closed unless all three reconstructed theta arrays exactly match the
previously recorded P38 checkpoints. No PW-EVAL, holdout or SemCor is read.
Match + reproducibility is evidence, not proof of historical optimizer state.
"""
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import tempfile
import time
from zipfile import ZipFile
import numpy as np
import jaxlib

from scripts import run_p38 as Q
from scripts.g4_adam_checkpoint_terra import verify_checkpoint
from scripts.g4_state_digest_terra import state_digest

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'artifacts' / 'terra_reconstructed_adam_p38'
KEYS = {'a', 'b', 'biases', 'internal', 'kappa', 'pi'}
FIXTURE_RUN = 'c706698cfca24d9cb675e43580de258c'
LOGGED_P38_SHA = 'd7b76630d903e6418a4d5e84b0e718e36cab077bb3efb9560413537c08497ad7'


def load_allowed_members(path):
    """Open only two exact NPY members; no other archive member is decoded."""
    with Path(path).open('rb') as source:
        with ZipFile(source) as z:
            names = z.namelist()
            keys = ('pw4_center', 'pw4_cues')
            if any(names.count(k + '.npy') != 1 or k in names for k in keys):
                raise RuntimeError('missing or duplicate allowed dataset member')
            result = {}
            for key in keys:
                with z.open(key + '.npy') as member:
                    result[key] = np.lib.format.read_array(member, allow_pickle=False)
            return result


def restore_original_transition(host, seed, centers, cues):
    """Local copy of P38 portable transition, additionally returning state."""
    started = time.monotonic()
    from word_energy import ising_selector_b as model
    from word_energy.sense_gate_training import CLIP, LR, batches
    from word_energy.shared_topics_training import peak_rss, MEM_LIMIT
    jax, jnp, optax = host.jax, host.jnp, host.optax
    f = model.make_functions(); params = model.init_params(seed, 2000, 2000, 'IB2')
    opt = optax.chain(optax.clip_by_global_norm(CLIP), optax.adam(LR)); state = opt.init(params)
    order = batches(len(centers), seed, 500)
    @jax.jit
    def step(p, st, c, u):
        value, grad = jax.value_and_grad(f['loss'])(p, c, u)
        update, st = opt.update(grad, st, p)
        return optax.apply_updates(p, update), st, value, optax.global_norm(grad)
    for i in range(500):
        params, state, value, norm = step(params, state, jnp.asarray(centers[order[i]]), jnp.asarray(cues[order[i]]))
        if not np.isfinite([float(value), float(norm)]).all():
            raise FloatingPointError('non-finite training value')
        if (i+1) % 500 == 0 and (peak_rss() > MEM_LIMIT or time.monotonic()-started > 1800):
            raise RuntimeError('compute budget exceeded')
    return params, state


def main():
    import jax
    from word_energy.text8_development import sha_array
    if os.name != 'nt' or not jax.config.read('jax_enable_x64') or jax.default_backend() != 'cpu':
        raise RuntimeError('Windows, CPU and x64 must be selected before launch')
    if OUTPUT.exists():
        raise FileExistsError('output exists; do not overwrite')
    recorded_bytes = (ROOT / '.p38_classical.json').read_bytes()
    recorded = json.loads(recorded_bytes)
    logged = (ROOT / 'mlruns' / '36' / 'c14d5dfe1cbe4ae69e25f6efd896b783' / 'artifacts' / 'classical.json').read_bytes()
    canonical = lambda obj: json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False)
    if (hashlib.sha256(logged).hexdigest() != LOGGED_P38_SHA
            or canonical(json.loads(logged)) != canonical(recorded) or recorded['spec_commit'] != Q.SPEC):
        raise RuntimeError('recorded P38 source/spec mismatch')
    if recorded['data']['fixture_run'] != FIXTURE_RUN or recorded['data']['keys_read'] != ['pw4_center', 'pw4_cues']:
        raise RuntimeError('recorded fixture identity/keys differ')
    archive_path = ROOT / 'mlruns' / '36' / FIXTURE_RUN / 'artifacts' / 'dataset' / 'v4_windows.npz'
    D = load_allowed_members(archive_path)
    if any(sha_array(D[k]) != recorded['data']['hashes'][k] for k in D):
        raise RuntimeError('raw pw4 hash mismatch')
    data, hashes = Q.make_pw2(D)
    if hashes != recorded['pw2_hashes']:
        raise RuntimeError('dataset hashes differ from recorded P38')
    preflight = []
    for seed in (17, 29, 43):
        name = f'IB2_{seed}_start'
        if recorded['manifest'][name]['updates'] != 500:
            raise RuntimeError('unexpected original update count')
        raw = (ROOT / '.p38_train' / (name + '.npz')).read_bytes()
        if hashlib.sha256(raw).hexdigest() != recorded['manifest'][name]['sha256']:
            raise RuntimeError('recorded checkpoint hash mismatch')
        with ZipFile(io.BytesIO(raw)) as z:
            if sorted(z.namelist()) != sorted(k + '.npy' for k in KEYS):
                raise RuntimeError('unexpected/duplicate checkpoint members')
        with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
            if set(archive.files) != KEYS:
                raise RuntimeError('unexpected checkpoint keys')
            expected = {key: np.asarray(archive[key]) for key in sorted(KEYS)}
        if any(a.dtype != np.float64 or not np.isfinite(a).all() for a in expected.values()):
            raise RuntimeError('invalid checkpoint dtype or values')
        shapes = {'a': (2000, 6), 'kappa': (2000, 6), 'pi': (2000,), 'b': (2000,),
                  'biases': (2000, 6), 'internal': (2000, 15)}
        if any(expected[k].shape != shapes[k] for k in KEYS):
            raise RuntimeError('invalid checkpoint shapes')
        preflight.append((seed, name, expected, hashlib.sha256(raw).hexdigest()))
    sources = ('scripts/rebuild_adam_terra.py', 'scripts/run_p38.py', 'word_energy/ising_selector_b.py',
               'word_energy/shared_topics_training.py', 'word_energy/sense_gate_training.py',
               'scripts/g4_adam_checkpoint_terra.py', 'scripts/g4_state_digest_terra.py',
               'scripts/g4_adam_probe_terra.py', 'scripts/g4_diagnostics_terra.py')
    source_hashes = {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in sources}
    # P38 transported int16, then train_core converted back to int64.
    centers = data['train_center'].astype(np.int16).astype(np.int64)
    cues = data['train_cues'].astype(np.int16).astype(np.int64)
    host = Q.Host(); prepared = []; reports = []
    for seed, name, expected, expected_sha in preflight:
        params, state = restore_original_transition(host, seed, centers, cues)
        digest = state_digest(params, state)
        if not verify_checkpoint(params, state, expected, expected_count=500, trusted_digest=digest):
            raise RuntimeError(f'seed {seed}: theta or optimizer schema/count differs')
        adam = state[1][0]
        arrays = {f'theta__{k}': np.asarray(params[k]) for k in sorted(KEYS)}
        arrays.update({f'mu__{k}': np.asarray(adam.mu[k]) for k in sorted(KEYS)})
        arrays.update({f'nu__{k}': np.asarray(adam.nu[k]) for k in sorted(KEYS)})
        arrays['count'] = np.asarray(adam.count)
        buf = io.BytesIO(); np.savez_compressed(buf, **arrays); blob = buf.getvalue()
        prepared.append((name + '_adam_rebuilt.npz', blob))
        reports.append({'seed': seed, 'original_theta_sha256': expected_sha, 'theta_matches_exactly': True, 'count': int(adam.count),
                        'state_sha256': digest, 'blob_sha256': hashlib.sha256(blob).hexdigest()})
    if source_hashes != {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in sources}:
        raise RuntimeError('source changed during reconstruction')
    report = {'scope': 'reconstructed Adam; historical moments not independently proven; source list incomplete',
              'fixture_run': FIXTURE_RUN, 'keys_read': ['pw4_center', 'pw4_cues'], 'dataset_hashes': hashes,
              'raw_pw4_hashes': {key: sha_array(D[key]) for key in D},
              'recorded_p38_json_sha256': hashlib.sha256(recorded_bytes).hexdigest(),
              'logged_p38_json_sha256': LOGGED_P38_SHA,
              'optimizer': 'clip_global_norm=5, Adam lr=.01, 500 updates', 'backend': jax.default_backend(),
              'jax': jax.__version__, 'jaxlib': jaxlib.__version__, 'numpy': np.__version__, 'optax': host.optax.__version__,
              'source_sha256': source_hashes,
              'python': platform.python_version(), 'platform': platform.platform(),
              'x64': bool(jax.config.read('jax_enable_x64')), 'seeds': reports}
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='terra_adam_', dir=OUTPUT.parent) as temp:
        temp_path = Path(temp)
        for name, blob in prepared:
            (temp_path / name).write_bytes(blob)
        (temp_path / 'report.json').write_text(json.dumps(report, sort_keys=True, indent=2), encoding='utf-8')
        os.rename(temp_path, OUTPUT)
    print(json.dumps(report, sort_keys=True))


if __name__ == '__main__':
    raise SystemExit('DISABLED: draft awaits provenance fixes and explicit authorization; no reconstruction was run')
