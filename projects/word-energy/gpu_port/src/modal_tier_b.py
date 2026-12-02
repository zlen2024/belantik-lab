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


CODE_ROOTS = ('scripts', 'word_energy', 'gpu_port/src')


def code_sha256(base):
    """Per-file SHA-256 of every .py the job could import (scripts/, word_energy/, gpu_port/src/) plus one tree digest over all of them.
    Locally `base` is the repo root, in the container /root; the image copies exactly these directories."""
    import hashlib
    base = Path(base); files = {}
    for root in CODE_ROOTS:
        for f in sorted((base/root).rglob('*.py')):
            if '__pycache__' in f.parts:
                continue
            files[f.relative_to(base).as_posix()] = hashlib.sha256(f.read_bytes()).hexdigest()
    digest = hashlib.sha256(''.join(f'{k}:{v}' + chr(10) for k, v in sorted(files.items())).encode()).hexdigest()
    return {'tree_digest': digest, 'n_files': len(files), 'files': files}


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
    info = {'code_sha256': code_sha256('/root'), 'backend': backend, 'devices': [f'{d.platform}:{d.device_kind}' for d in jax.devices()], 'nvidia_smi': smi, 'jax': jax.__version__,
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
        import numpy as np
        finite = bool(np.isfinite(np.asarray(out[0])).all() and np.isfinite(np.asarray(out[1])).all() and all(np.isfinite(v) for v in out[2]) and (out[3] is None or np.isfinite(out[3])))
        equal = ((h == c['ref_hashes']) and finite) if c.get('ref_hashes') else None
        rows.append({'name': c['name'], 'equal': equal, 'finite': finite, 'seconds': secs, 'cold': cold, 'k': len(c['cues']), 'segments': c['warm'] + c['n'], 'hashes': h})
        if payload.get('return_x'):
            rows[-1]['x'] = out[0]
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
    if res.get('info') and res['info'].get('code_sha256'):
        res['info']['code_sha256'] = {k: v for k, v in res['info']['code_sha256'].items() if k != 'files'}
    elapsed = res.get('elapsed_s', wall); res.update({'subset': subset, 'budget_s': budget_s, 'wall_local_s': wall, 'rate_nominal_usd_s': RATE_NOMINAL, 'rate_upper_usd_s': RATE_UPPER,
                                                       'cost_nominal_usd': elapsed*RATE_NOMINAL, 'cost_upper_usd': elapsed*RATE_UPPER})
    local_sha = code_sha256(ROOT); remote_sha = (res.get('info') or {}).get('code_sha256')
    res['code_sha256_local'] = {k: v for k, v in local_sha.items() if k != 'files'}; res['code_sha256_remote'] = None if not remote_sha else {k: v for k, v in remote_sha.items() if k != 'files'}
    res['code_sha256_match'] = bool(remote_sha is not None and remote_sha.get('tree_digest') == local_sha['tree_digest'])
    arrays = res.pop('mismatch_arrays', {})
    if arrays:
        import numpy as np
        d = ROOT/'gpu_port'/'results'/'gpu_mismatch'; d.mkdir(parents=True, exist_ok=True)
        for n, a in arrays.items():
            np.savez_compressed(d/f'{n}.npz', cold_h=a['cold_h'], logical_spins=a['logical_spins'], swap_acc=np.asarray(a['swap_acc'], np.float64),
                                cf_acc=np.asarray([np.nan if a['cf_acc'] is None else a['cf_acc']]))
    (ROOT/'gpu_port'/'results'/f'tier_b_{subset}.json').write_text(json.dumps(res, indent=1, default=str), encoding='utf-8')
    rows = res.get('rows', [])
    print('RESULT', json.dumps({'error': res.get('error'), 'code_sha256_match': res['code_sha256_match'], 'info': {k: v for k, v in (res.get('info') or {}).items() if k != 'code_sha256'}, 'n': len(rows), 'equal': sum(bool(r['equal']) for r in rows), 'partial': res.get('partial'),
                                'elapsed_s': round(elapsed, 1), 'cost_nominal_usd': round(res['cost_nominal_usd'], 4), 'cost_upper_usd': round(res['cost_upper_usd'], 4)}, default=str), flush=True)
    for r in rows:
        print('CASE', r['name'], 'equal', r['equal'], 'cold' if r['cold'] else 'hot', round(r['seconds'], 2), flush=True)
    if not res['code_sha256_match']:
        raise SystemExit('FAIL-CLOSED: code SHA of the GPU job differs from the local code tree')
    if res.get('error') or not all(r['equal'] for r in rows) or res.get('partial'):
        raise SystemExit('FAIL-CLOSED: error, partial run or a non-identical/non-finite case')


def _stats_from_x(theta, w, cues, x):
    """Posterior summary from the cold readings x only (same post-processing as run_p48.pt_post_fast)."""
    import numpy as np
    from scripts import run_r5_thrml as R, run_r5b_pt as Bm, run_z1gpt as G
    p = {a: np.asarray(v) for a, v in theta.items()}; f, PP, _, _ = R.classical(p); ex = R.exact_posterior(f, PP, w, list(cues)); st = Bm.stats_fc(x); z = G.score_z(st, ex)
    return {'mean': float(st['mean']), 'se': float(st['se']), 'oracle': float(ex), 'z': float(z), 'rhat': float(st['rhat']), 'ess': float(st['ess']), 'converged': bool(G.converged(st, z))}



@app.function(gpu=GPU, cpu=CPU, memory=MEM_MB, timeout=1700, retries=0)
def gpu_batch_posteriors(payload):
    """A4 (batched) sampler for a list of cases; returns rows like gpu_job (name, hashes, finite, x) so Tier C can use either candidate."""
    t_start = time.monotonic()
    import importlib.metadata as md
    import subprocess
    sys.path.insert(0, '/root'); sys.path.insert(0, '/root/gpu_port/src')
    import jax
    backend = jax.default_backend()
    smi = subprocess.run(['nvidia-smi', '--query-gpu=name,driver_version,memory.total', '--format=csv,noheader'], capture_output=True, text=True).stdout.strip()
    info = {'code_sha256': code_sha256('/root'), 'backend': backend, 'devices': [f'{d.platform}:{d.device_kind}' for d in jax.devices()], 'nvidia_smi': smi, 'jax': jax.__version__,
            'versions': {p: (md.version(p) if p in {d.metadata['Name'] for d in md.distributions()} else None) for p in ('jaxlib', 'jax-cuda12-plugin', 'jax-cuda12-pjrt', 'nvidia-cuda-runtime-cu12', 'thrml', 'numpy')}}
    if backend not in ('gpu', 'cuda'):
        return {'error': f'backend is {backend!r}, not a GPU; refusing to label this run as GPU', 'info': info}
    from scripts import run_r5_thrml as R
    R._imports()
    import numpy as np
    from fingerprint import output_hashes
    from batch_harness import run_cases
    out, gsecs, t_inputs = run_cases(payload['cases'], payload['thetas'], chunk=payload.get('chunk', 48), guard=True)
    rows = []
    for c in payload['cases']:
        o = out[c['name']]
        finite = bool(np.isfinite(np.asarray(o[0])).all() and np.isfinite(np.asarray(o[1])).all() and all(np.isfinite(v) for v in o[2]) and (o[3] is None or np.isfinite(o[3])))
        rows.append({'name': c['name'], 'hashes': output_hashes(o), 'finite': finite, 'x': o[0], 'equal': None})
    return {'info': info, 'rows': rows, 'partial': False, 'elapsed_s': time.monotonic() - t_start, 'group_seconds': gsecs, 'host_inputs_seconds': t_inputs}

@app.local_entrypoint()
def tier_c(steps: int = 2, budget_s: float = 300., impl: str = 'a3'):
    """Tier C, Branch 1 (frozen in CRITIC.md section 1): 2 steps x 3 seeds = 288 posteriors, M3, key(51); CPU official vs GPU arm.
    Host optimizer (optax, restored Adam) runs locally for BOTH arms; only the sampler differs. Pass iff every posterior output is bitwise equal and theta after 2 updates is bitwise equal."""
    import numpy as np
    sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(Path(__file__).resolve().parent))
    from word_energy.ising.exact_training import _imports
    _, _, optax = _imports()
    from scripts import fast_pt, run_p38 as Q, run_p40 as P40, run_p47, run_p48 as P
    from scripts.run_p38b import load_theta
    from word_energy.sense_gate_training import CLIP, LR
    from fingerprint import output_hashes
    D, dinfo = Q.load_pw4(); d, _ = Q.make_pw2(D); ntr = len(d['train_center']); host = Q.Host(); opt = optax.chain(optax.clip_by_global_norm(CLIP), optax.adam(LR))
    assert sorted(dinfo['keys_read']) == ['pw4_center', 'pw4_cues']
    start = {}
    for s in P.SEEDS:
        th, _ = load_theta(f'IB2_{s}_start'); _, _, st = P40.restored_state(host, s, d['train_center'], d['train_cues']); start[s] = (host.P(th), st)
    arms = {a: {s: start[s][0] for s in P.SEEDS} for a in ('cpu', 'gpu')}; states = {a: {s: start[s][1] for s in P.SEEDS} for a in ('cpu', 'gpu')}
    thetas_all, rec, gpu_cost, infos, records, local_sha = {}, [], 0., [], [], code_sha256(ROOT)
    import hashlib
    for t in range(steps):
        per_arm = {}
        for arm in ('cpu', 'gpu'):
            cases = []
            for s in P.SEEDS:
                idx, ws, us = P.batch_rows(d, ntr, s, t); th = {k: np.asarray(v) for k, v in arms[arm][s].items()}; thetas_all[f'{arm}_{s}_{t}'] = th
                for n_i, i in enumerate(idx):
                    w, c2 = int(d['train_center'][i]), [int(x) for x in d['train_cues'][i][:2]]
                    for j, S in enumerate(Q.subsets(c2)):
                        pi = 3*n_i + j; cases.append({'name': f'{arm}_{s}_{t}_{pi}', 'theta_key': f'{arm}_{s}_{t}', 'w': w, 'cues': [int(x) for x in S], 'key_path': [51, s, t, pi], 'warm': 50, 'n': 100, 'seed': s})
            if arm == 'cpu':
                outs = {}
                for c in cases:
                    out, _ = run_p47.run(fast_pt.pt_cf_cached, thetas_all[c['theta_key']], c['w'], c['cues'], tuple(c['key_path']), c['warm'], c['n']); outs[c['name']] = (output_hashes(out), out[0])
            else:
                use = {k: v for k, v in thetas_all.items() if k.startswith('gpu_') and k.endswith(f'_{t}')}
                res = (gpu_job if impl == 'a3' else gpu_batch_posteriors).remote({'thetas': use, 'cases': cases, 'budget_s': budget_s, 'return_x': True}); infos.append({'t': t, 'elapsed_s': res.get('elapsed_s'), 'info': res.get('info')})
                if res.get('error') or res.get('partial') or len(res['rows']) != len(cases):
                    raise SystemExit(f'GPU call failed or partial: {res.get("error")} partial={res.get("partial")}')
                if ((res.get('info') or {}).get('code_sha256') or {}).get('tree_digest') != local_sha['tree_digest'] or not all(r['finite'] for r in res['rows']):
                    raise SystemExit('GPU job code SHA differs from the local code or a GPU output is non-finite')
                gpu_cost += res['elapsed_s']*RATE_UPPER; outs = {r['name']: (r['hashes'], r['x']) for r in res['rows']}
            per_arm[arm] = (cases, outs)
            for s in P.SEEDS:
                idx, ws, us = P.batch_rows(d, ntr, s, t); cs = [c for c in cases if c['seed'] == s]
                sts_ = [_stats_from_x(thetas_all[c['theta_key']], c['w'], c['cues'], outs[c['name']][1]) for c in cs]; rh = np.array([q['mean'] for q in sts_])
                if not np.isfinite(rh).all() or not all(np.isfinite(q['z']) for q in sts_):
                    raise SystemExit(f'non-finite posterior statistic in arm {arm}, seed {s}, step {t}')
                records += [{'arm': arm, 't': t, 'seed': s, 'name': c['name'], 'hashes': outs[c['name']][0], 'mean': q['mean'], 'se': q['se'], 'z': q['z'], 'converged': q['converged']} for c, q in zip(cs, sts_)]
                u, states[arm][s] = opt.update(host.grad(arms[arm][s], ws, us, rh, Q.coef(P.B)), states[arm][s], arms[arm][s]); arms[arm][s] = host.optax.apply_updates(arms[arm][s], u)
        cc, co = per_arm['cpu']; gc, go = per_arm['gpu']
        eq = [co[a['name']][0] == go[b['name']][0] for a, b in zip(cc, gc)]
        def tsha(P_): return hashlib.sha256(b''.join(np.asarray(P_[k]).tobytes() for k in sorted(P_))).hexdigest()
        def fin(P_): return all(bool(np.isfinite(np.asarray(v)).all()) for v in P_.values())
        theta_sha = {a: {s: tsha(arms[a][s]) for s in P.SEEDS} for a in ('cpu', 'gpu')}; theta_finite = {a: {s: fin(arms[a][s]) for s in P.SEEDS} for a in ('cpu', 'gpu')}
        theta_eq = {s: bool(theta_sha['cpu'][s] == theta_sha['gpu'][s] and theta_finite['cpu'][s] and theta_finite['gpu'][s]) for s in P.SEEDS}
        rec.append({'t': t, 'n_posteriors': len(cc), 'n_equal': int(sum(eq)), 'theta_equal_after_update': theta_eq, 'theta_sha256': theta_sha, 'theta_finite': theta_finite}); print('STEP', t, json.dumps({k: v for k, v in rec[-1].items() if k not in ('theta_sha256',)}), flush=True)
    ok = all(r['n_equal'] == r['n_posteriors'] for r in rec) and all(all(r['theta_equal_after_update'].values()) for r in rec) and len(rec) == steps
    res = {'steps': rec, 'pass': bool(ok), 'n_total': sum(r['n_posteriors'] for r in rec), 'gpu_cost_upper_usd': gpu_cost, 'gpu_calls': infos, 'code_sha256_local': {k: v for k, v in local_sha.items() if k != 'files'}, 'records': records, 'sampler': 'M3 warm50 n100 key(51)',
           'optimizer': 'optax clip5+adam.01 on host (laptop) for both arms'}
    res['impl'] = impl
    (ROOT/'gpu_port'/'results'/('tier_c_smoke.json' if impl == 'a3' else f'tier_c_smoke_{impl}.json')).write_text(json.dumps(res, indent=1, default=str), encoding='utf-8')
    print('TIER_C', json.dumps({k: res[k] for k in ('pass', 'n_total', 'gpu_cost_upper_usd')}), flush=True)


@app.function(gpu=GPU, cpu=CPU, memory=MEM_MB, timeout=1700, retries=0)
def gpu_job_batch(payload):
    """A4 on the GPU: identity cases (116) then the 144-posterior P48 step run twice (cold, hot), all batched (vmapped). Compares every output
    fingerprint with the CPU reference; records the code tree digest, GPU info and separate timings (shared host ladder prep vs candidate)."""
    t_start = time.monotonic()
    import importlib.metadata as md
    import subprocess
    sys.path.insert(0, '/root'); sys.path.insert(0, '/root/gpu_port/src')
    import jax
    backend = jax.default_backend()
    smi = subprocess.run(['nvidia-smi', '--query-gpu=name,driver_version,memory.total', '--format=csv,noheader'], capture_output=True, text=True).stdout.strip()
    info = {'code_sha256': code_sha256('/root'), 'backend': backend, 'devices': [f'{d.platform}:{d.device_kind}' for d in jax.devices()], 'nvidia_smi': smi, 'jax': jax.__version__,
            'versions': {p: (md.version(p) if p in {d.metadata['Name'] for d in md.distributions()} else None) for p in ('jaxlib', 'jax-cuda12-plugin', 'jax-cuda12-pjrt', 'nvidia-cuda-runtime-cu12', 'thrml', 'numpy')}}
    if backend not in ('gpu', 'cuda'):
        return {'error': f'backend is {backend!r}, not a GPU; refusing to label this run as GPU', 'info': info}
    from scripts import run_r5_thrml as R
    R._imports()
    import numpy as np
    from fingerprint import output_hashes
    from batch_harness import run_cases
    chunk = payload.get('chunk', 48); phases = {}
    def phase(name, cases):
        if time.monotonic() - t_start > payload['budget_s']:
            return {'skipped': 'budget'}
        t0 = time.monotonic(); out, gsecs, t_inputs = run_cases(cases, payload['thetas'], chunk=chunk, guard=True); wall = time.monotonic() - t0
        rows = []
        for c in cases:
            o = out[c['name']]; h = output_hashes(o)
            finite = bool(np.isfinite(np.asarray(o[0])).all() and np.isfinite(np.asarray(o[1])).all() and all(np.isfinite(v) for v in o[2]) and (o[3] is None or np.isfinite(o[3])))
            rows.append({'name': c['name'], 'equal': bool(h == c['ref_hashes'] and finite), 'finite': finite, 'hashes': h})
        return {'rows': rows, 'group_seconds': gsecs, 'host_inputs_seconds': t_inputs, 'wall_seconds': wall, 'candidate_seconds': sum(gsecs.values()), 'n': len(cases)}
    ident = [c for c in payload['cases'] if not c['name'].startswith('B_')]; bench = [c for c in payload['cases'] if c['name'].startswith('B_')]
    phases['identity'] = phase('identity', ident); phases['bench_cold'] = phase('bench_cold', bench); phases['bench_hot'] = phase('bench_hot', bench)
    return {'info': info, 'phases': phases, 'elapsed_s': time.monotonic() - t_start, 'chunk': chunk}


@app.local_entrypoint()
def batch(budget_s: float = 600., chunk: int = 48):
    thetas, cases = _cases('full')
    upper = (budget_s + 90)*RATE_UPPER
    print(f'ESTIMATE batch cases={len(cases)} budget_s={budget_s} nominal<={budget_s*RATE_NOMINAL:.3f} upper<={upper:.3f} USD', flush=True)
    t0 = time.monotonic(); res = gpu_job_batch.remote({'thetas': thetas, 'cases': cases, 'budget_s': budget_s, 'chunk': chunk}); wall = time.monotonic() - t0
    local_sha = code_sha256(ROOT); remote = (res.get('info') or {}).get('code_sha256') or {}
    res['code_sha256_local'] = {k: v for k, v in local_sha.items() if k != 'files'}; res['code_sha256_match'] = bool(remote.get('tree_digest') == local_sha['tree_digest'])
    if res.get('info') and res['info'].get('code_sha256'):
        res['info']['code_sha256'] = {k: v for k, v in res['info']['code_sha256'].items() if k != 'files'}
    elapsed = res.get('elapsed_s', wall); res.update({'wall_local_s': wall, 'cost_nominal_usd': elapsed*RATE_NOMINAL, 'cost_upper_usd': elapsed*RATE_UPPER, 'cost_upper_wall_usd': wall*RATE_UPPER})
    (ROOT/'gpu_port'/'results'/'tier_b_batch.json').write_text(json.dumps(res, indent=1, default=str), encoding='utf-8')
    summ = {}
    for name, ph in (res.get('phases') or {}).items():
        if 'rows' in ph:
            summ[name] = {'n': ph['n'], 'equal': sum(r['equal'] for r in ph['rows']), 'candidate_s': round(ph['candidate_seconds'], 2), 'host_inputs_s': round(ph['host_inputs_seconds'], 2), 'groups': {k: round(v, 2) for k, v in ph['group_seconds'].items()}}
        else:
            summ[name] = ph
    print('RESULT', json.dumps({'error': res.get('error'), 'sha_match': res['code_sha256_match'], 'devices': (res.get('info') or {}).get('devices'), 'phases': summ, 'elapsed_s': round(elapsed, 1),
                                'cost_nominal_usd': round(res['cost_nominal_usd'], 4), 'cost_upper_usd': round(res['cost_upper_usd'], 4)}), flush=True)
    ok_b = all(ph.get('rows') and all(r['equal'] for r in ph['rows']) for ph in (res.get('phases') or {}).values()) and bool((res.get('phases') or {}))
    if not res['code_sha256_match'] or res.get('error') or not ok_b:
        raise SystemExit('FAIL-CLOSED: code SHA mismatch, error, skipped phase or a non-identical case')
