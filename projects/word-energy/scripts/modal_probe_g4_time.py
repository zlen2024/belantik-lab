"""Pindaan 50c draft v2 section 0: blind timing probe of one hybrid step. Only in-function seconds leave the container.
  .venv/Scripts/python -m modal run scripts/modal_probe_g4_time.py::probe
Keys [501, 4, 17, 0, posterior, a] with a = 2..7 (G4-0 uses a in {0, 1}). Nothing hashed by the G4-0 manifest is modified.
"""
from pathlib import Path
import json
import sys
import time

import modal

ROOT = Path(__file__).resolve().parents[1]
PINS = ['jax==0.12.0.1', 'jaxlib==0.12.0.1', 'numpy==2.5.4', 'optax==0.2.9', 'thrml==0.1.4', 'equinox==0.13.8', 'jaxtyping==0.3.11', 'scipy==1.18.1']
SHIPPED = ('run_r5_thrml.py', 'run_r5b_pt.py', 'run_z1g.py', 'run_z1gpt.py', 'run_g1.py', 'g23_common.py', 'run_p38.py', 'run_p40.py', 'run_p41.py',
           'run_p42.py', 'run_p43.py', 'fast_pt.py')
image = modal.Image.debian_slim(python_version='3.13').pip_install(*PINS).env({'PYTHONPATH': '/root'}).add_local_dir(
    ROOT/'word_energy', remote_path='/root/word_energy', ignore=['**/__pycache__/**'])
for f_ in SHIPPED:
    image = image.add_local_file(ROOT/'scripts'/f_, f'/root/scripts/{f_}')
image = image.add_local_file(ROOT/'gpu_port'/'src'/'batch_harness.py', '/root/gpu_port/src/batch_harness.py')
app = modal.App('word-energy-g4-probe', image=image)
WARM, N_SEG, WIN_PER_JOB, TIMEOUT_S = 50, 100, 4, 300
SEED, T, ATTEMPTS = 17, 0, (2, 3, 4, 5, 6, 7)
OUT = ROOT/'.p50c_probe.json'


def _work(theta, wins, seed, t, attempt):
    """Same work as modal_g4_0a._sample; every result is thrown away."""
    import hashlib
    import numpy as np
    from scripts import run_r5_thrml as R, run_z1gpt as G, fast_pt as F, run_p38 as Q
    assert attempt >= 2
    jax, _, _ = R._imports(); p = {k: np.asarray(v) for k, v in theta.items()}
    for i, w, c2 in wins:
        for j, S in enumerate(Q.subsets(c2)):
            pi = 3*i + j; path = (501, 4, seed, t, pi, attempt); key = jax.random.key(path[0])
            for v in path[1:]:
                key = jax.random.fold_in(key, v)
            rng = np.random.default_rng(np.random.SeedSequence(list(path))); cfr = np.random.default_rng(np.random.SeedSequence(list(path) + [7]))
            x = F.pt_cf_cached(G.gadget_ladder(p, w, S), len(S), key, rng, WARM, N_SEG, cfr)[0]
            f, PP, _, _ = R.classical(p); hashlib.sha256(np.packbits(x.astype(bool), axis=1).tobytes()); float(R.exact_posterior(f, PP, w, S))


@app.function(cpu=1.0, memory=2048, timeout=TIMEOUT_S, retries=0, max_containers=12)
def probe_job(theta, wins, seed, t, attempt):
    from gpu_port.src.batch_harness import cached_classical
    t0 = time.perf_counter()
    with cached_classical():
        _work(theta, wins, seed, t, attempt)
    return {'seconds': time.perf_counter() - t0}


def choose_cap(rounds, failed):
    """Frozen-in-draft rule: m = median of rounds 2..6; m <= 65 -> 4.0; <= 82 -> 4.3; else (or any failure) no freeze."""
    import statistics
    if failed or len(rounds) != len(ATTEMPTS):
        return None, None
    m = statistics.median(rounds[1:])
    return m, 4.0 if m <= 65 else 4.3 if m <= 82 else None


def inputs():
    import numpy as np
    sys.path.insert(0, str(ROOT))
    from scripts import run_g4_0a as L, modal_g4_0a as M
    ctx, st = L.seed_setup(SEED)
    assert st['fixtures_ok']
    return {k: np.asarray(v) for k, v in st['P0'].items()}, M.jobs_for(ctx, {k: np.asarray(v) for k, v in st['P0'].items()}, SEED, T)


@app.local_entrypoint()
def probe():
    sys.path.insert(0, str(ROOT))
    import mlflow
    from scripts import g23_common as G23, run_p38 as Q
    from word_energy.tracking import tracking_uri
    if OUT.exists():
        raise SystemExit('probe record exists: the probe runs once')
    theta, groups = inputs()
    assert len(groups) == 4
    jobs, failed = [], None
    for a in ATTEMPTS:
        try:
            res = list(probe_job.starmap([(theta, w, SEED, T, a) for w in groups]))
        except Exception as e:
            failed = f'{type(e).__name__}: {str(e)[:200]}'; break
        assert all(set(r) == {'seconds'} for r in res)
        jobs.append([r['seconds'] for r in res]); print('ROUND', len(jobs), 'billed s', round(sum(jobs[-1]), 1), flush=True)
    rounds = [sum(j) for j in jobs]; m, cap = choose_cap(rounds, failed)
    cost = G23.cost(sum(rounds) + (4*TIMEOUT_S if failed else 0))
    rec = {'job_seconds': jobs, 'round_seconds': rounds, 'median_warm_s': m, 'cap': cap, 'failed': failed, 'cost_upper_usd': cost,
           'keys': f'[501,4,{SEED},{T},posterior,a] a={list(ATTEMPTS)}'}
    OUT.write_text(json.dumps(rec, indent=1), encoding='utf-8')
    mlflow.set_tracking_uri(tracking_uri()); mlflow.set_experiment(Q.EXPERIMENT)
    with mlflow.start_run(run_name='g4-probe-step-time'):
        mlflow.set_tags({'stage': 'pindaan50c-probe', 'execution_tier': 'thrml_simulator', 'device_class': 'remote_simulator', 'semcor_read': 'false',
                         'pw_eval_read': 'false', 'blind_timing_only': 'true'})
        mlflow.log_artifact(str(OUT)); mlflow.log_artifact(__file__)
        mlflow.log_metric('cost_upper_usd', cost)
        if m is not None:
            mlflow.log_metric('median_warm_s', m)
    print('PROBE median warm s', m, 'cap', cap, 'failed', failed, 'cost upper', round(cost, 4))
