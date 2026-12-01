"""Tier B (GPU identity) and speed benchmark of the guarded PT+CF candidate on a Modal GPU. Modal only; extro-sim is NOT used.
  .venv/Scripts/python -m modal run gpu_port/src/modal_tier_b.py --subset smoke --budget-s 150
  .venv/Scripts/python -m modal run gpu_port/src/modal_tier_b.py --subset full  --budget-s 1300
Approved by the user: Modal GPU, total <= USD 0.50 for all GPU tests; only synthetic data or pw4_* keys; backend must really be a GPU
(the remote function refuses to run and reports an error if jax.default_backend() is not gpu/cuda; no CPU fallback labelled GPU).
The remote job stops itself when its time budget is spent and returns the partial result.
"""
from pathlib import Path
import json
import sys
import time

import modal

_PARENTS = Path(__file__).resolve().parents
ROOT = _PARENTS[2] if len(_PARENTS) > 2 else Path('/root')       # inside the container the file sits at /root/modal_tier_b.py
PINS = ['jax[cuda12]==0.12.0.1', 'numpy==2.5.4', 'optax==0.2.9', 'thrml==0.1.4', 'equinox==0.13.8', 'jaxtyping==0.3.11', 'scipy==1.18.1']
GPU, CPU, MEM_MB = 'T4', 2.0, 8192
RATE_NOMINAL = 0.000150 + CPU*0.0000131 + (MEM_MB/1024)*0.00000222                    # USD / s, Modal pricing page (read 2026-12-02)
RATE_UPPER = 0.000150 + 3*(CPU*0.0000131 + (MEM_MB/1024)*0.00000222)                   # project convention: CPU/memory portion x3
image = (modal.Image.debian_slim(python_version='3.13').pip_install(*PINS).env({'PYTHONPATH': '/root'})
         .add_local_dir(ROOT/'word_energy', remote_path='/root/word_energy', ignore=['**/__pycache__/**'])
         .add_local_dir(ROOT/'scripts', remote_path='/root/scripts', ignore=['**/__pycache__/**'])
         .add_local_dir(ROOT/'gpu_port'/'src', remote_path='/root/gpu_port/src', ignore=['**/__pycache__/**']))
app = modal.App('word-energy-gpu-port', image=image)


@app.function(gpu=GPU, cpu=CPU, memory=MEM_MB, timeout=1700, retries=0)
def gpu_job(payload):
    """payload: {'thetas': {key: theta}, 'cases': [...], 'budget_s': float, 'max_mismatch_arrays': int}. Runs the guarded candidate on the GPU."""
    t_start = time.monotonic()
    import importlib.metadata as md
    import subprocess
    sys.path.insert(0, '/root'); sys.path.insert(0, '/root/gpu_port/src')
    import jax
    backend = jax.default_backend()
    smi = subprocess.run(['nvidia-smi', '--query-gpu=name,driver_version,memory.total', '--format=csv,noheader'], capture_output=True, text=True).stdout.strip()
    info = {'backend': backend, 'devices': [f'{d.platform}:{d.device_kind}' for d in jax.devices()], 'nvidia_smi': smi, 'jax': jax.__version__,
            'versions': {p: (md.version(p) if p in {d.metadata['Name'] for d in md.distributions()} else None) for p in
                         ('jaxlib', 'jax-cuda12-plugin', 'jax-cuda12-pjrt', 'nvidia-cuda-runtime-cu12', 'nvidia-cudnn-cu12', 'thrml', 'numpy', 'scipy')}}
    if backend not in ('gpu', 'cuda'):
        return {'error': f'backend is {backend!r}, not a GPU; refusing to label this run as GPU', 'info': info}
    from scripts import run_p47, run_r5_thrml as R
    R._imports()                                                       # float64, as in every other run
    from fingerprint import output_hashes
    from guarded_sampler import guarded_pt_cf
    rows, arrays, seen = [], {}, set()
    partial = False
    for c in payload['cases']:
        if time.monotonic() - t_start > payload['budget_s']:
            partial = True; break
        theta = payload['thetas'][c['theta_key']]
        out, secs = run_p47.run(guarded_pt_cf, theta, c['w'], c['cues'], tuple(c['key_path']), c['warm'], c['n'])
        h = output_hashes(out); sig = (len(c['cues']), c['warm'] + c['n']); cold = sig not in seen; seen.add(sig)
        equal = (h == c['ref_hashes']) if c.get('ref_hashes') else None
        rows.append({'name': c['name'], 'equal': equal, 'seconds': secs, 'cold': cold, 'k': len(c['cues']), 'segments': c['warm'] + c['n'], 'hashes': h})
        if equal is False and len(arrays) < payload.get('max_mismatch_arrays', 0):
            arrays[c['name']] = {'cold_h': out[0], 'logical_spins': out[1], 'swap_acc': list(out[2]), 'cf_acc': out[3]}
    return {'info': info, 'rows': rows, 'partial': partial, 'elapsed_s': time.monotonic() - t_start, 'mismatch_arrays': arrays,
            'devices_after': [str(d) for d in jax.devices()]}


def _cases(subset):
    sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(Path(__file__).resolve().parent))
    from export_cpu_ref import build_items
    from scripts import run_p47
    index = json.loads((ROOT/'gpu_port'/'results'/'cpu_ref_index.json').read_text(encoding='utf-8'))
    byname = {c['name']: c for c in index['cases']}; items, _, _ = build_items(); thetas, cases = {}, []
    for setting, (arm, warm, n) in run_p47.SETTINGS.items():
        for kind, ident, theta, w, cues, keypath in items:
            name = f'{setting}_{kind}_{ident}'; thetas[name] = theta; ref = byname[name]
            cases.append({'name': name, 'theta_key': name, 'w': int(w), 'cues': [int(x) for x in cues], 'key_path': list(keypath(arm)), 'warm': warm, 'n': n, 'ref_hashes': ref['hashes']})
    if subset == 'smoke':                                           # one k=2 M3, one k=1 M3 (cold + hot), one k=2 R
        pick = ['M3_H_0', 'M3_S_0', 'M3_S_1', 'R_H_0']
        cases = [c for n in pick for c in cases if c['name'] == n]
    elif subset == 'full':
        cases.sort(key=lambda c: (c['n'] > 100, c['name']))         # M3 first, then R, then the 144-posterior P48 step (benchmark, also bitwise-checked)
        from bench_ref import bench_cases
        bthetas, bcases = bench_cases(); bench = json.loads((ROOT/'gpu_port'/'results'/'cpu_bench.json').read_text(encoding='utf-8'))
        refs = {r['name']: r['ref_hashes'] for r in bench['rows']}
        for k, v in bthetas.items():
            thetas[k] = v
        cases += [dict(c, ref_hashes=refs[c['name']]) for c in bcases]
    used = {c['theta_key'] for c in cases}
    return {k: v for k, v in thetas.items() if k in used}, cases


@app.local_entrypoint()
def main(subset: str = 'smoke', budget_s: float = 150., max_mismatch_arrays: int = 4):
    thetas, cases = _cases(subset)
    upper = budget_s*RATE_UPPER + 90*RATE_UPPER                      # budget + container start / compile margin (billed while the function runs)
    print(f'ESTIMATE subset={subset} cases={len(cases)} budget_s={budget_s} nominal<={budget_s*RATE_NOMINAL:.3f} upper<={upper:.3f} USD', flush=True)
    t0 = time.monotonic(); res = gpu_job.remote({'thetas': thetas, 'cases': cases, 'budget_s': budget_s, 'max_mismatch_arrays': max_mismatch_arrays}); wall = time.monotonic() - t0
    elapsed = res.get('elapsed_s', wall); res.update({'subset': subset, 'budget_s': budget_s, 'wall_local_s': wall, 'rate_nominal_usd_s': RATE_NOMINAL, 'rate_upper_usd_s': RATE_UPPER,
                                                       'cost_nominal_usd': elapsed*RATE_NOMINAL, 'cost_upper_usd': elapsed*RATE_UPPER})
    arrays = res.pop('mismatch_arrays', {})
    if arrays:
        import numpy as np
        d = ROOT/'gpu_port'/'results'/'gpu_mismatch'; d.mkdir(parents=True, exist_ok=True)
        for n, a in arrays.items():
            np.savez_compressed(d/f'{n}.npz', cold_h=a['cold_h'], logical_spins=a['logical_spins'], swap_acc=np.asarray(a['swap_acc'], np.float64),
                                cf_acc=np.asarray([np.nan if a['cf_acc'] is None else a['cf_acc']]))
    (ROOT/'gpu_port'/'results'/f'tier_b_{subset}.json').write_text(json.dumps(res, indent=1, default=str), encoding='utf-8')
    rows = res.get('rows', [])
    print('RESULT', json.dumps({'error': res.get('error'), 'info': res.get('info'), 'n': len(rows), 'equal': sum(bool(r['equal']) for r in rows), 'partial': res.get('partial'),
                                'elapsed_s': round(elapsed, 1), 'cost_nominal_usd': round(res['cost_nominal_usd'], 4), 'cost_upper_usd': round(res['cost_upper_usd'], 4)}, default=str), flush=True)
    for r in rows:
        print('CASE', r['name'], 'equal', r['equal'], 'cold' if r['cold'] else 'hot', round(r['seconds'], 2), flush=True)
