"""Terra's bounded software fixture for the G4 chunk bug, not an ML run.

Single T4 job; synthetic inputs only, no project data or training. The result
does not certify a posterior test or physical hardware.
"""
from pathlib import Path
import hashlib
import json
import time
import modal

ROOT = Path(__file__).resolve().parents[1]
KERNEL = ROOT / 'scripts' / 'g4_vec_jax.py'
image = (modal.Image.debian_slim(python_version='3.13')
         .pip_install('jax[cuda12]==0.12.0.1', 'numpy==2.5.4', 'scipy==1.18.1')
         .env({'PYTHONPATH': '/root'})
         .add_local_file(KERNEL, '/root/scripts/g4_vec_jax.py'))
app = modal.App('terra-g4-chunk-fixture', image=image)


@app.function(gpu='T4', cpu=2, memory=4096, timeout=120, retries=0)
def fixture(expected_sha):
    import jax
    import numpy as np
    from unittest.mock import patch
    from scripts import g4_vec_jax as J

    start = time.monotonic()
    digest = hashlib.sha256(Path('/root/scripts/g4_vec_jax.py').read_bytes()).hexdigest()
    if digest != expected_sha or jax.default_backend() not in ('gpu', 'cuda'):
        raise RuntimeError('code hash or GPU backend mismatch')
    seen = []
    def fake_sim(key, r, rho):
        seen.append(np.asarray(r).tolist())
        return r
    def fake_rule(cnt, r):
        return np.zeros(len(r), dtype=np.int8), np.asarray(r)
    with patch.object(J, '_sim', side_effect=fake_sim), patch.object(J, 'rule_A_from_counts', side_effect=fake_rule):
        counts, classes = J.null_cell(jax.random.key(2), [.1, .2, .3, .4, .5], .2, 5, [.25], chunk=2)
    if seen != [[.1, .2], [.3, .4], [.5, .5]] or counts.tolist() != [2] or classes.tolist() != [5, 0, 0, 0]:
        raise AssertionError('chunk identity or padding mismatch')
    cnt = J.sim_counts(jax.random.key(3), jax.numpy.full((4,), .1), jax.numpy.full((4,), .2))
    cls, p = J.rule_A_from_counts(cnt, jax.numpy.full((4,), .1))
    if len(cls) != 4 or len(p) != 4:
        raise AssertionError('unexpected actual GPU result shape')
    return {'result': 'pass', 'scope': 'synthetic software fixture only',
            'backend': jax.default_backend(), 'devices': [str(x) for x in jax.devices()],
            'jax': jax.__version__, 'x64': bool(jax.config.read('jax_enable_x64')),
            'kernel_sha256': digest, 'chunks': seen, 'counts': counts.tolist(),
            'actual_gpu_shape': list(cnt.shape), 'seconds': time.monotonic()-start}


@app.local_entrypoint()
def main():
    digest = hashlib.sha256(KERNEL.read_bytes()).hexdigest()
    result = fixture.remote(digest)
    print(json.dumps(result, sort_keys=True))
