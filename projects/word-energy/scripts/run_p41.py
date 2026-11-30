"""Pindaan 41 / P41 (spec frozen in commit 222b337): stationary-init control on the P40 hard posteriors. Local only (Modal USD 0).
  .venv/Scripts/python scripts/run_p41.py
Arms: D = hinton_init (as P40), E = exact stationary init per rung (logical from the exact rung law, auxiliaries from their exact
conditional). Sampling keys are shared: key(41) folded with (target, k); swap rng SeedSequence([41, target, k]); E init SeedSequence([41, target, k, 1]).
pt_state below is a copy of run_z1gpt.pt_gadget (mode 'state') with an init hook and cold logical-state recording; F2 checks it is
bitwise equal to g23_common.pt_post when the init is hinton_init.
"""
from pathlib import Path
import hashlib, json, math, sys, time
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import run_r5_thrml as R, run_r5b_pt as B, run_z1g as Z, run_z1gpt as G, g23_common as C, run_p38 as Q, run_p40 as P

SPEC = '222b337'; KEYS = 5; WARM, N_SEG = 200, 1000; ZBAR = 3/math.sqrt(KEYS); Z_EACH = 4.
SEED = 17


def pt_state(lad, k, key, rng, warm, n, init_fn=None):
    """Copy of G.pt_gadget(mode='state'). init_fn(s, model, blocks, ki) -> list of (C, len) bool arrays, or None for hinton_init.
    Returns cold h readout x (C, n), cold logical spins (C, n, 1+6k), acceptance per edge."""
    jax, jnp, _ = R._imports()
    from thrml import Block, SpinNode, SamplingSchedule, sample_states
    from thrml.models import IsingEBM, IsingSamplingProgram, hinton_init
    Rn = len(lad); Cn = B.C; nl = 1 + 6*k; idx = Z.gadget_blocks(k, lad[0]['n_aux']); ng = len(lad[0]['gadget'][0])
    seg = SamplingSchedule(n_warmup=B.SWEEPS, n_samples=1, steps_per_sample=1); steps, init = [], []
    for s in range(Rn):
        bg, eg, Jg = lad[s]['gadget']; nodes = [SpinNode() for _ in range(ng)]
        model = IsingEBM(nodes, [(nodes[u], nodes[v]) for u, v in eg], jnp.asarray(bg), jnp.asarray(Jg), jnp.array(1.0))
        blocks = [Block([nodes[i] for i in blk]) for blk in idx]; prog = IsingSamplingProgram(model, blocks, [])
        steps.append(jax.jit(jax.vmap(lambda i, kk, prog=prog, blocks=blocks: [x[-1] for x in sample_states(kk, prog, seg, i, [], blocks)])))
        key, ki = jax.random.split(key)
        init.append([np.array(a) for a in hinton_init(ki, model, blocks, (Cn,))] if init_fn is None else init_fn(s))
    phys = [[a.copy() for a in init[s]] for s in range(Rn)]; acc = np.zeros(Rn - 1); tried = np.zeros(Rn - 1); cold, cold_l = [], []
    for t in range(warm + n):
        for s in range(Rn):
            key, kr = jax.random.split(key); st = steps[s]([jnp.asarray(a) for a in phys[s]], jax.random.split(kr, Cn)); phys[s] = [np.array(a) for a in st]
        S = [B.to_spins(phys[s], idx, ng)[:, :nl] for s in range(Rn)]
        for i in range(t % 2, Rn - 1, 2):
            Li, Lj = lad[i]['logical'], lad[i + 1]['logical']
            pa = B.accept_prob(B.energy(S[i], *Li), B.energy(S[i + 1], *Lj), B.energy(S[i + 1], *Li), B.energy(S[i], *Lj))
            sw = rng.random(Cn) < pa; acc[i] += sw.sum(); tried[i] += Cn
            for b in range(len(idx)):
                a_, c_ = phys[i][b].copy(), phys[i + 1][b].copy(); phys[i][b][sw], phys[i + 1][b][sw] = c_[sw], a_[sw]
            Si, Sj = S[i].copy(), S[i + 1].copy(); S[i][sw], S[i + 1][sw] = Sj[sw], Si[sw]
        if t >= warm:
            cold.append(phys[0][0][:, 0].astype(np.float64)); cold_l.append(S[0].astype(np.int8))
    return np.stack(cold, 1), np.stack(cold_l, 1), (acc/np.maximum(tried, 1)).tolist()


def stationary_init(lad, k, rng):
    """init_fn for arm E: per rung, C logical states from the exact rung law (gadget marginal), auxiliaries from their conditional."""
    idx = Z.gadget_blocks(k, lad[0]['n_aux']); nl = 1 + 6*k

    def fn(s):
        b, e, J = lad[s]['logical']; Sg, lw = Z.logical_logweights(b, e, J, k, True); p = np.exp(lw - lw.max()); p /= p.sum()
        L = Sg[rng.choice(len(p), size=B.C, p=p)]                                  # (C, nl) in {-1,+1}
        bg, eg, Jg = lad[s]['gadget']; full = np.zeros((B.C, len(bg))); full[:, :nl] = L; field = np.zeros((B.C, len(bg)))
        for (u, v), j in zip(eg, Jg):
            if v >= nl:
                field[:, v] += j*L[:, u]
            elif u >= nl:
                field[:, u] += j*L[:, v]
        for a in range(nl, len(bg)):
            pa = 1/(1 + np.exp(-2*(bg[a] + field[:, a]))); full[:, a] = np.where(rng.random(B.C) < pa, 1., -1.)
        return [(full[:, blk] > 0) for blk in idx]
    return fn


def rung_law(lad, k, s=0):
    b, e, J = lad[s]['logical']; Sg, lw = Z.logical_logweights(b, e, J, k, True); p = np.exp(lw - lw.max()); return Sg, p/p.sum()


def basin_star(lad, k, pos):
    """A* = argmax p(cluster | h=-1) of the 6-leaf cluster at position pos, rung 1, exact logical law (critic definition)."""
    b, e, J = lad[0]['logical']; S, lw = Z.logical_logweights(b, e, J, k, False); p = np.exp(lw - lw.max()); p /= p.sum()
    cl = S[:, 1 + 6*pos:7 + 6*pos]; Astar = cl[np.argmax(np.where(S[:, 0] < 0, p, 0))]; return Astar, float(p[(cl@Astar) < 0].sum())


def run_one(theta, w, S, target, k, arm, pos):
    jax, _, _ = R._imports(); t0 = time.monotonic(); p = {a: np.asarray(v) for a, v in theta.items()}; lad = G.gadget_ladder(p, w, S); kk = len(S)
    key = jax.random.fold_in(jax.random.fold_in(jax.random.key(41), target), k); rng = np.random.default_rng(np.random.SeedSequence([41, target, k]))
    fn = None if arm == 'D' else stationary_init(lad, kk, np.random.default_rng(np.random.SeedSequence([41, target, k, 1])))
    x, L, acc = pt_state(lad, kk, key, rng, WARM, N_SEG, fn)
    f, PP, _, _ = R.classical(p); ex = R.exact_posterior(f, PP, w, S); st = B.stats_fc(x); z = G.score_z(st, ex); Cn, N = x.shape
    out = {'target': target, 'k': k, 'arm': arm, 'w': int(w), 'S': list(S), 'oracle': ex, **st, 'z': z, 'converged': G.converged(st, z),
           'tau': Cn*N/st['ess'] if st['ess'] > 0 else float('inf'), 'acceptance_per_edge': acc, 'seconds': time.monotonic() - t0}
    if pos is not None:
        Astar, massB = basin_star(lad, kk, pos); ov = L[:, :, 1 + 6*pos:7 + 6*pos].astype(np.float64)@Astar
        inB = ov < 0; out.update({'frac_B': float(inB.mean()), 'frac_B_per_chain': inB.mean(1).tolist(), 'mass_B_exact': massB})
    return out


# ---------------------------------------------------------------- reconstruction, targets, decision

def reconstruct():
    """theta at the start of t = 5 and t = 6 of the P40 seed-17 hybrid trajectory, from the logged gadget means (F1)."""
    from scripts.run_p38b import load_theta
    res = json.loads((ROOT/'.p40_results.json').read_text()); rows = [r for r in res['rows'] if r['seed'] == SEED]
    D, dinfo = Q.load_pw4(); d, _ = Q.make_pw2(D); ntr = len(d['train_center']); host = Q.Host()
    th, sha = load_theta(f'IB2_{SEED}_start'); opt, _, st = P.restored_state(host, SEED, d['train_center'], d['train_cues']); Pm = host.P(th)
    out, diff, rows_t = {}, {}, {}
    for t in range(7):
        _, ws, us = P.batch_rows(d, ntr, SEED, t); rr = sorted([r for r in rows if r['t'] == t], key=lambda r: r['post'])
        assert all(int(r['w']) == int(w) for r, w in zip(rr, ws)), 'window mismatch'
        diff[t] = float(np.abs(host.r_exact(Pm, ws, us) - np.array([r['oracle'] for r in rr])).max()); rows_t[t] = rr
        if t in (5, 6):
            out[t] = {a: np.asarray(v, np.float64) for a, v in Pm.items()}
        if t < 6:
            g = host.grad(Pm, ws, us, np.array([r['mean'] for r in rr]), Q.coef(P.B)); u, st = opt.update(g, st, Pm); Pm = host.optax.apply_updates(Pm, u)
    return out, diff, rows_t, dinfo


def targets(rows_t):
    """T1 t5 w150 S, T2 t5 w150 S\\1, T3 t6 w444 S (cue position of the hard cluster), C0 = first t5 posterior with tau < 2 and |z| < 2."""
    def find(t, w, S):
        m = [r for r in rows_t[t] if int(r['w']) == w and list(r['cues']) == S]; assert len(m) == 1; return m[0]
    c0 = next(r for r in rows_t[5] if r['tau'] < 2 and abs(r['z']) < 2)
    return [(1, 5, 150, [53, 1716], 1, find(5, 150, [53, 1716])), (2, 5, 150, [1716], 0, find(5, 150, [1716])),
            (3, 6, 444, [56, 1285], 1, find(6, 444, [56, 1285])), (0, 5, int(c0['w']), list(c0['cues']), None, c0)]


def summarize(rows):
    out = {}
    for tg in sorted({r['target'] for r in rows}):
        for arm in ('D', 'E'):
            zs = [r['z'] for r in rows if r['target'] == tg and r['arm'] == arm]
            out[f'{tg}{arm}'] = {'zbar': float(np.mean(zs)), 'z': zs, 'max_abs_z': float(np.max(np.abs(zs)))}
    return out


def decide(fixtures_ok, rows, summ):
    if not fixtures_ok or len(rows) != 4*2*KEYS or not all(np.isfinite(r['z']) for r in rows):
        return 'p41_invalid'
    cal = {tg: abs(summ[f'{tg}E']['zbar']) <= ZBAR and summ[f'{tg}E']['max_abs_z'] <= Z_EACH for tg in (0, 1, 2, 3)}
    if not all(cal[tg] for tg in (1, 2, 3)):
        return 'p41_kernel_or_se'
    if cal[0] and summ['1D']['zbar'] > ZBAR:
        return 'p41_transient'
    return 'p41_inconclusive'


def lean_ok():
    import subprocess
    r = subprocess.run(['lake', 'env', 'lean', 'P41Stationary.lean'], cwd=ROOT/'theory', stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=900)
    return r.returncode == 0 and 'sorry' not in r.stdout + r.stderr and 'sorryAx' not in r.stdout, r.returncode, r.stdout[-2000:]


def main():
    import mlflow
    from word_energy.tracking import RunContract, log_contract, tracking_uri
    t0 = time.monotonic(); th, diff, rows_t, dinfo = reconstruct(); f1 = {'oracle_max_abs_diff': diff, 'keys_read': dinfo['keys_read'],
                                                                           'ok': max(diff[5], diff[6]) <= 1e-12 and sorted(dinfo['keys_read']) == ['pw4_center', 'pw4_cues']}
    print('F1', json.dumps(f1), flush=True)
    tg = targets(rows_t)
    # F2: copy == pt_post bitwise (hinton init, n=200, warm=5)
    _, _, w2, S2, _, _ = tg[0]; ref = C.pt_post(th[5], w2, S2, (41, 9), (41, 9), n=200, warm=5)
    jax, _, _ = R._imports(); lad = G.gadget_ladder({a: np.asarray(v) for a, v in th[5].items()}, w2, S2)
    x2, _, _ = pt_state(lad, len(S2), jax.random.fold_in(jax.random.key(41), 9), np.random.default_rng(np.random.SeedSequence([41, 9])), 5, 200)
    f2 = {'equal': hashlib.sha256(np.packbits(x2.astype(bool), axis=1).tobytes()).hexdigest() == ref['trace_sha256']}; print('F2', f2, flush=True)
    # F3: init E exactness on T1 rung 1
    _, t1, w1, S1, pos1, _ = tg[0]; lad1 = G.gadget_ladder({a: np.asarray(v) for a, v in th[t1].items()}, w1, S1)
    Sg, pr = rung_law(lad1, 2); f, PP, _, _ = R.classical({a: np.asarray(v) for a, v in th[t1].items()}); orc = R.exact_posterior(f, PP, w1, S1)
    marg = float(pr[Sg[:, 0] > 0].sum()); Astar, massB = basin_star(lad1, 2, pos1)
    rng = np.random.default_rng(np.random.SeedSequence([41, 3])); fn = stationary_init(lad1, 2, rng); draws = []
    idx = Z.gadget_blocks(2, lad1[0]['n_aux']); ng = len(lad1[0]['gadget'][0])
    for _ in range(100_000//B.C + 1):
        draws.append(B.to_spins(fn(0), idx, ng)[:, :13])
    Dr = np.concatenate(draws)[:100_000]; hm = float((Dr[:, 0] > 0).mean()); fb = float(((Dr[:, 1 + 6*pos1:7 + 6*pos1]@Astar) < 0).mean())
    f3 = {'marginal_vs_oracle': abs(marg - orc), 'h_mean': hm, 'h_z': (hm - orc)/math.sqrt(orc*(1 - orc)/len(Dr)), 'fracB': fb, 'massB': massB,
          'B_z': (fb - massB)/math.sqrt(massB*(1 - massB)/len(Dr))}
    f3['ok'] = bool(f3['marginal_vs_oracle'] <= 1e-12 and abs(f3['h_z']) <= 4 and abs(f3['B_z']) <= 4); print('F3', json.dumps(f3), flush=True)
    lean = lean_ok(); print('F4 lean', lean[:2], flush=True)
    fixtures_ok = bool(f1['ok'] and f2['equal'] and f3['ok'] and lean[0])
    rows = []
    for target, t, w, S, pos, prow in tg:
        for k in range(KEYS):
            for arm in ('D', 'E'):
                r = run_one(th[t], w, S, target, k, arm, pos); r['p40_z'] = prow['z']; rows.append(r)
                print('RUN', json.dumps({a: (round(v, 4) if isinstance(v, float) else v) for a, v in r.items() if a in ('target', 'k', 'arm', 'oracle', 'mean', 'z', 'rhat', 'ess', 'tau', 'frac_B', 'mass_B_exact', 'seconds')}), flush=True)
    summ = summarize(rows); verdict = decide(fixtures_ok, rows, summ)
    out = {'spec_commit': SPEC, 'F1': f1, 'F2': f2, 'F3': f3, 'F4': {'ok': lean[0], 'exit': lean[1], 'tail': lean[2]}, 'targets': [(a, b, c, d_, e) for a, b, c, d_, e, _ in tg],
           'rows': rows, 'summary': summ, 'zbar_limit': ZBAR, 'verdict': verdict, 'wall_seconds': time.monotonic() - t0, 'cost_usd_modal': 0.}
    (ROOT/'.p41_results.json').write_text(json.dumps(out, indent=1, default=str))
    mlflow.set_tracking_uri(tracking_uri()); mlflow.set_experiment(Q.EXPERIMENT)
    with mlflow.start_run(run_name='p41-stationary-init') as run:
        mlflow.set_tags({'stage': 'pindaan41-p41', 'execution_tier': 'thrml_simulator', 'device_class': 'cpu_gpu_simulator', 'verdict': verdict, 'semcor_read': 'false', 'pw_eval_read': 'false'})
        log_contract(mlflow, RunContract('thrml_simulator', 'cpu_gpu_simulator', 'P41 stationary-init control on P40 hard posteriors (local THRML)', 'logP~ = sum b s + sum J s s (gadget)', '{-1,+1} spins; r(h=+1)',
                     'beta = 1; kappa ladder 1,.7,.5,.35,.25', 'gadget pt_state 200 warm + 1000 segments; arms hinton vs exact stationary init', 41, 'reconstructed P40 seed-17 theta (pw4_* only)', '3 hard + 1 easy posterior x 5 keys',
                     'gadget k=2 43 spins, k=1 22 spins', 'post hoc selected windows; exact init only feasible for small graphs; local simulator', chain_count=32, burn_in=WARM, sample_count=N_SEG), {'verdict': verdict})
        mlflow.log_dict(out, 'results.json'); mlflow.log_artifact(str(ROOT/'scripts'/'run_p41.py'), 'source_snapshot'); mlflow.log_artifact(str(ROOT/'theory'/'P41Stationary.lean'), 'lean')
        print('RUN_ID', run.info.run_id)
    print('VERDICT', verdict, json.dumps({a: {'zbar': round(v['zbar'], 3), 'max_abs_z': round(v['max_abs_z'], 3)} for a, v in summ.items()}))


if __name__ == '__main__':
    main()
