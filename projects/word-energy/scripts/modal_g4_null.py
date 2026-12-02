"""Pilot / calibration of candidate rule A (Pindaan 50a v3 draft) on a Modal T4 GPU. EXPLORATORY: informs the design; NOT G4-0 evidence.
  .venv/Scripts/python -m modal run scripts/modal_g4_null.py::main --n-cell 20000000
User approval (2 Dec 2026, chat): "Ya, Modal", plan of USD <= 1.5 (Modal only; smoke 1e7 tests first; pw4_* oracles only, no data read here).
The remote function refuses to run on a non-GPU backend, checks the SHA-256 of the shipped kernel against the local one, and stops itself at budget_s.
"""
from pathlib import Path
import hashlib
import json
import sys
import time

import modal

ROOT = Path(__file__).resolve().parents[1]
GPU, CPU, MEM_MB = 'T4', 2.0, 8192
RATE_NOMINAL = 0.000150 + CPU*0.0000131 + (MEM_MB/1024)*0.00000222
RATE_UPPER = 0.000150 + 3*(CPU*0.0000131 + (MEM_MB/1024)*0.00000222)
ALPHAS = (1e-3, 1e-4, 1e-5, 1e-6, 1e-7)
RHOS_REAL = (0., .2, .4, .55); RHOS_STRESS = (.7, .85); RS = (.003, .01, .1, .5)
image = (modal.Image.debian_slim(python_version='3.13').pip_install('jax[cuda12]==0.12.0.1', 'numpy==2.5.4', 'scipy==1.18.1').env({'PYTHONPATH': '/root'})
         .add_local_file(ROOT/'scripts'/'g4_vec_jax.py', '/root/scripts/g4_vec_jax.py'))
app = modal.App('word-energy-g4-null', image=image)


@app.function(gpu=GPU, cpu=CPU, memory=MEM_MB, timeout=1700, retries=0)
def run_cells(payload):
    t_start = time.monotonic(); sys.path.insert(0, '/root')
    import importlib.metadata as md
    import subprocess
    import jax
    backend = jax.default_backend(); smi = subprocess.run(['nvidia-smi', '--query-gpu=name,driver_version', '--format=csv,noheader'], capture_output=True, text=True).stdout.strip()
    digest = hashlib.sha256(Path('/root/scripts/g4_vec_jax.py').read_bytes()).hexdigest()
    info = {'backend': backend, 'devices': [f'{d.platform}:{d.device_kind}' for d in jax.devices()], 'nvidia_smi': smi, 'jax': jax.__version__, 'kernel_sha256': digest,
            'jaxlib': md.version('jaxlib'), 'x64': bool(jax.config.read('jax_enable_x64'))}
    if backend not in ('gpu', 'cuda'):
        return {'error': f'backend is {backend!r}, not a GPU; refusing to label this run as GPU', 'info': info}
    if digest != payload['kernel_sha256']:
        return {'error': 'kernel SHA-256 differs from the local file', 'info': info}
    from scripts import g4_vec_jax as J
    info['x64_after_kernel_import'] = bool(jax.config.read('jax_enable_x64'))
    out = []; partial = False
    for i, (rho, r) in enumerate(payload['cells']):
        if time.monotonic() - t_start > payload['budget_s']:
            partial = True; break
        t0 = time.monotonic(); key = jax.random.fold_in(jax.random.key(payload['seed']), i)
        counts, cls = J.null_cell(key, r, rho, payload['n_cell'], ALPHAS, chunk=payload['chunk'])
        out.append({'rho': rho, 'r': r, 'n': payload['n_cell'], 'counts': counts.tolist(), 'classes': cls.tolist(), 'seconds': time.monotonic() - t0})
    return {'info': info, 'cells': out, 'partial': partial, 'elapsed_s': time.monotonic() - t_start}


def _eval(cells):
    """Pre-specified decision rule (draft v3 section 0): for cells with >= 2e5 tested, counts at alpha in {1e-3, 1e-4, 1e-5} <= 1.5*alpha*n + 3*sqrt(alpha*n)."""
    rows = []; ok = True
    for c in cells:
        n_tested = c['n'] - c['classes'][1]*0 - c['classes'][2] - c['classes'][3]     # testable plus degenerate (p defined)
        row = {'rho': c['rho'], 'r': c['r'], 'n_tested': n_tested, 'classes': c['classes'], 'rates': {f'{a:g}': c['counts'][k]/max(n_tested, 1) for k, a in enumerate(ALPHAS)}, 'counts': dict(zip([f'{a:g}' for a in ALPHAS], c['counts']))}
        if c['rho'] in RHOS_REAL and n_tested >= 2e5:
            for k, a in enumerate(ALPHAS[:3]):
                lim = 1.5*a*n_tested + 3*(a*n_tested)**.5
                if c['counts'][k] > lim:
                    ok = False; row.setdefault('violations', []).append({'alpha': a, 'count': c['counts'][k], 'limit': lim})
        rows.append(row)
    return ok, rows


@app.local_entrypoint()
def main(n_cell: int = 20_000_000, smoke_total: int = 10_000_000, budget_main_s: float = 1200., guard_usd: float = 1.4, chunk: int = 100_000):
    cells = [(rho, r) for rho in RHOS_REAL + RHOS_STRESS for r in RS]; digest = hashlib.sha256((ROOT/'scripts'/'g4_vec_jax.py').read_bytes()).hexdigest(); spent = 0.; res_all = {}
    n_smoke = max(chunk, smoke_total//len(cells)); budget_smoke = 300.
    print(f'ESTIMATE smoke: {len(cells)} cells x {n_smoke} tests, budget {budget_smoke:.0f}s -> nominal<={budget_smoke*RATE_NOMINAL:.3f} upper<={(budget_smoke + 90)*RATE_UPPER:.3f} USD', flush=True)
    t0 = time.monotonic(); sm = run_cells.remote({'cells': cells, 'n_cell': n_smoke, 'budget_s': budget_smoke, 'seed': 1, 'chunk': chunk, 'kernel_sha256': digest}); wall = time.monotonic() - t0
    if sm.get('error'):
        raise SystemExit('FAIL-CLOSED: ' + sm['error'])
    spent += sm['elapsed_s']*RATE_UPPER; tests = sum(c['n'] for c in sm['cells']); us = sm['elapsed_s']/max(tests, 1)*1e6
    print('SMOKE', json.dumps({'info': sm['info'], 'cells': len(sm['cells']), 'partial': sm['partial'], 'tests': tests, 'elapsed_s': round(sm['elapsed_s'], 1), 'us_per_test_incl_compile': round(us, 2), 'spent_upper_usd': round(spent, 4)}), flush=True)
    (ROOT/'.g4_null_smoke.json').write_text(json.dumps(sm, indent=1), encoding='utf-8')
    if sm['partial']:
        raise SystemExit('smoke did not finish within its budget; not launching the main run')
    # steady-state rate from the slowest-to-fastest cell seconds (compile is in the first cell only)
    per_cell = sorted(c['seconds'] for c in sm['cells']); steady = per_cell[len(per_cell)//2]/n_smoke
    n_main = int(min(n_cell, max(chunk, (budget_main_s*.8)/max(steady, 1e-9)/len(cells))//chunk*chunk)); proj_s = steady*n_main*len(cells) + 90
    proj_usd = spent + proj_s*RATE_UPPER
    print(f'ESTIMATE main: n_cell={n_main}, projected {proj_s:.0f}s -> upper total {proj_usd:.3f} USD (guard {guard_usd})', flush=True)
    if proj_usd > guard_usd:
        raise SystemExit(f'projected cost {proj_usd:.2f} > guard {guard_usd}; stopping (ask the user)')
    t0 = time.monotonic(); mn = run_cells.remote({'cells': cells, 'n_cell': n_main, 'budget_s': budget_main_s, 'seed': 2, 'chunk': chunk, 'kernel_sha256': digest}); wall = time.monotonic() - t0
    if mn.get('error'):
        raise SystemExit('FAIL-CLOSED: ' + mn['error'])
    spent += mn['elapsed_s']*RATE_UPPER; ok, rows = _eval(mn['cells'])
    res_all = {'smoke': sm, 'main': mn, 'n_cell_main': n_main, 'rule_A_passes_prespecified_check': bool(ok and not mn['partial']), 'evaluation': rows, 'spent_upper_usd': spent,
               'spent_nominal_usd': (sm['elapsed_s'] + mn['elapsed_s'])*RATE_NOMINAL, 'kernel_sha256': digest, 'label': 'exploratory pilot; not G4-0 evidence'}
    (ROOT/'.g4_null_pilot.json').write_text(json.dumps(res_all, indent=1), encoding='utf-8')
    print('MAIN', json.dumps({'cells': len(mn['cells']), 'partial': mn['partial'], 'elapsed_s': round(mn['elapsed_s'], 1), 'spent_upper_usd': round(spent, 4)}), flush=True)
    for r in rows:
        print('ROW', r['rho'], r['r'], 'tested', r['n_tested'], 'cls', r['classes'], {k: v for k, v in r['counts'].items()}, 'VIOL' if r.get('violations') else '', flush=True)
    print('RULE_A_PASS', res_all['rule_A_passes_prespecified_check'], flush=True)
