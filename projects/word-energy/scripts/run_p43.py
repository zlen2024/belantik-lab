"""Pindaan 43 / P43 (spec frozen in commit c3b8690): exact cluster-flip (CF) Metropolis move for leaf basins. Local only (Modal USD 0).
  .venv/Scripts/python scripts/run_p43.py
CF move for cue j: flip the 6 leaves of cue j and the auxiliaries of its 15 internal leaf-leaf edges (a deterministic involution);
accept with min(1, exp(dlogP)), dlogP from the logical weights (aux terms t (a x + b y) are invariant under the joint flip; F3 checks
this against the full gadget weight). PT+CF = run_p41.pt_state with one CF proposal per cue, per rung, per chain after every Gibbs segment.
"""
from pathlib import Path
import hashlib, json, math, sys, time
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import run_r5_thrml as R, run_r5b_pt as B, run_z1g as Z, run_z1gpt as G, g23_common as C, run_p38 as Q, run_p41 as P41, run_p42 as P42

SPEC = 'c3b8690'; N_INV = 50_000; Z_INV = 3.86; KEYS = 20; ZBAR = 3/math.sqrt(KEYS); Z_EACH = 3.84; WARM, N_SEG = 200, 1000


def cf_sets(lad, k):
    """Global gadget indices flipped by CF for each cue j: its 6 leaves plus the aux of its internal edges (recomputed from Z.gadget's order)."""
    _, edges, _ = lad[0]['logical']; nl = 1 + 6*k; t = nl; aux_of = {}
    for (x, y) in edges:
        if x != 0:
            aux_of[(x, y)] = t; t += 1
    out = []
    for j in range(k):
        leaves = list(range(1 + 6*j, 7 + 6*j)); aux = [a for (x, y), a in aux_of.items() if x in leaves and y in leaves]
        assert len(aux) == 15 and all((x in leaves) == (y in leaves) for (x, y) in aux_of), 'unexpected gadget structure'
        out.append((leaves, aux))
    return out


def block_pos(idx):
    """global gadget index -> (block, column)."""
    return {g: (b, c) for b, blk in enumerate(idx) for c, g in enumerate(blk)}


def cf_step(lad, phys, k, idx, ng, rng, sets, pos):
    """One CF proposal per cue on every rung for every row. Returns new phys and acceptance per (rung, cue)."""
    nl = 1 + 6*k; acc = {}
    for s in range(len(lad)):
        for j, (leaves, aux) in enumerate(sets):
            L = B.to_spins(phys[s], idx, ng)[:, :nl]; L2 = L.copy(); L2[:, leaves] *= -1
            dlog = R.log_weight(L2, *lad[s]['logical']) - R.log_weight(L, *lad[s]['logical'])
            ok = rng.random(L.shape[0]) < np.exp(np.minimum(0., dlog)); acc[(s, j)] = float(ok.mean())
            for g in leaves + aux:
                b, c = pos[g]; phys[s][b][ok, c] = ~phys[s][b][ok, c]
    return phys, acc


def pt_cf(lad, k, key, rng, warm, n, cf_rng=None, init_fn=None):
    """run_p41.pt_state plus CF after each Gibbs segment (cf_rng None -> identical to pt_state). Returns x, cold logical L, swap acc, CF acc."""
    jax, jnp, _ = R._imports()
    from thrml import Block, SpinNode, SamplingSchedule, sample_states
    from thrml.models import IsingEBM, IsingSamplingProgram, hinton_init
    Rn = len(lad); Cn = B.C; nl = 1 + 6*k; idx = Z.gadget_blocks(k, lad[0]['n_aux']); ng = len(lad[0]['gadget'][0]); pos = block_pos(idx); sets = cf_sets(lad, k)
    seg = SamplingSchedule(n_warmup=B.SWEEPS, n_samples=1, steps_per_sample=1); steps, init = [], []
    for s in range(Rn):
        bg, eg, Jg = lad[s]['gadget']; nodes = [SpinNode() for _ in range(ng)]
        model = IsingEBM(nodes, [(nodes[u], nodes[v]) for u, v in eg], jnp.asarray(bg), jnp.asarray(Jg), jnp.array(1.0))
        blocks = [Block([nodes[i] for i in blk]) for blk in idx]; prog = IsingSamplingProgram(model, blocks, [])
        steps.append(jax.jit(jax.vmap(lambda i, kk, prog=prog, blocks=blocks: [x[-1] for x in sample_states(kk, prog, seg, i, [], blocks)])))
        key, ki = jax.random.split(key)
        init.append([np.array(a) for a in hinton_init(ki, model, blocks, (Cn,))] if init_fn is None else init_fn(s))
    phys = [[a.copy() for a in init[s]] for s in range(Rn)]; acc = np.zeros(Rn - 1); tried = np.zeros(Rn - 1); cold, cold_l = [], []; cf_acc = []
    for t in range(warm + n):
        for s in range(Rn):
            key, kr = jax.random.split(key); st = steps[s]([jnp.asarray(a) for a in phys[s]], jax.random.split(kr, Cn)); phys[s] = [np.array(a) for a in st]
        if cf_rng is not None:
            phys, a = cf_step(lad, phys, k, idx, ng, cf_rng, sets, pos); cf_acc.append(np.mean(list(a.values())))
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
    return np.stack(cold, 1), np.stack(cold_l, 1), (acc/np.maximum(tried, 1)).tolist(), float(np.mean(cf_acc)) if cf_acc else None


def run_one(theta, w, S, target, k, arm, pos):
    jax, _, _ = R._imports(); t0 = time.monotonic(); p = {a: np.asarray(v) for a, v in theta.items()}; lad = G.gadget_ladder(p, w, S); kk = len(S)
    key = jax.random.fold_in(jax.random.fold_in(jax.random.key(43), target), k); rng = np.random.default_rng(np.random.SeedSequence([43, target, k]))
    cfr = np.random.default_rng(np.random.SeedSequence([43, target, k, 7])) if arm == 'CF' else None
    x, L, acc, cfa = pt_cf(lad, kk, key, rng, WARM, N_SEG, cfr)
    f, PP, _, _ = R.classical(p); ex = R.exact_posterior(f, PP, w, S); st = B.stats_fc(x); z = G.score_z(st, ex); Cn, Nn = x.shape
    out = {'target': target, 'k': k, 'arm': arm, 'w': int(w), 'S': list(S), 'oracle': ex, **st, 'z': z, 'converged': G.converged(st, z),
           'tau': Cn*Nn/st['ess'] if st['ess'] > 0 else float('inf'), 'swap_acc': acc, 'cf_acc': cfa, 'seconds': time.monotonic() - t0}
    if pos is not None:
        Astar, massB = P41.basin_star(lad, kk, pos); inB = (L[:, :, 1 + 6*pos:7 + 6*pos].astype(np.float64)@Astar) < 0
        out.update({'frac_B': float(inB.mean()), 'mass_B_exact': massB, 'crossings': int(np.abs(np.diff(inB.astype(int), axis=1)).sum())})
    return out


N_INV_TESTS = 90                  # Pindaan 45 E4: invariance checked before part B rows (B is skipped when A fails)


def decide(fixtures_ok, inv_tests, rows, n_expected):
    ikeys = {(t['target'], t['stage'], t['rung'], t['stat']) for t in inv_tests}
    if not fixtures_ok or len(inv_tests) != N_INV_TESTS or len(ikeys) != N_INV_TESTS or not all(np.isfinite(t['z']) for t in inv_tests):
        return 'p43_invalid', {}
    if any(abs(t['z']) > Z_INV for t in inv_tests):
        return 'p43_not_invariant', {}
    rkeys = {(r['target'], r['k'], r['arm']) for r in rows}
    if len(rows) != n_expected or len(rkeys) != n_expected or not all(np.isfinite(r['z']) for r in rows):
        return 'p43_invalid', {}
    cal = {}
    for tg in (0, 1, 2, 3):
        zs = [r['z'] for r in rows if r['arm'] == 'CF' and r['target'] == tg]; conv = all(r['converged'] for r in rows if r['arm'] == 'CF' and r['target'] == tg)
        cal[tg] = bool(abs(np.mean(zs)) <= ZBAR and max(abs(z) for z in zs) <= Z_EACH and conv)
    return ('p43_calibrated' if all(cal.values()) else 'p43_still_biased'), cal


def main():
    import mlflow
    from word_energy.tracking import RunContract, log_contract, tracking_uri
    jax, _, _ = R._imports(); t0 = time.monotonic(); th, diff, rows_t, dinfo = P41.reconstruct()
    f1 = {'oracle_max_abs_diff': {t: diff[t] for t in (5, 6)}, 'keys_read': dinfo['keys_read'], 'ok': max(diff[5], diff[6]) <= 1e-12 and sorted(dinfo['keys_read']) == ['pw4_center', 'pw4_cues']}
    print('F1', json.dumps(f1), flush=True)
    import subprocess
    r = subprocess.run(['lake', 'env', 'lean', 'P43ClusterFlip.lean'], cwd=ROOT/'theory', stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=900)
    lean = (r.returncode == 0 and 'sorry' not in r.stdout + r.stderr, r.returncode); print('F4', lean, flush=True)
    tg = P41.targets(rows_t); f2, f3, inv_tests, inv_desc = [], [], [], {}
    for target, t, w, S, pos, _ in tg:
        if target == 0:
            continue
        p = {a: np.asarray(v) for a, v in th[t].items()}; lad = G.gadget_ladder(p, w, S); k = len(S); nl = 1 + 6*k
        idx = Z.gadget_blocks(k, lad[0]['n_aux']); ng = len(lad[0]['gadget'][0]); pos_map = block_pos(idx); sets = cf_sets(lad, k)
        # F2: CF off == run_p41.pt_state bitwise (n=200, warm=5)
        kf = jax.random.fold_in(jax.random.key(43), 900 + target); xa, _, _ = P41.pt_state(lad, k, kf, np.random.default_rng(np.random.SeedSequence([43, 900 + target])), 5, 200)
        xb, _, _, _ = pt_cf(lad, k, kf, np.random.default_rng(np.random.SeedSequence([43, 900 + target])), 5, 200, None)
        f2.append(bool(np.array_equal(xa, xb)))
        # F3: CF dlogP from logical terms == full gadget weight difference, 1,000 random gadget states per rung and cue
        rng = np.random.default_rng(np.random.SeedSequence([43, 800 + target])); worst = 0.
        for s in range(len(lad)):
            bg, eg, Jg = lad[s]['gadget']; X = rng.choice([-1., 1.], size=(1000, ng))
            for leaves, aux in sets:
                X2 = X.copy(); X2[:, leaves + aux] *= -1
                full = R.log_weight(X2, bg, eg, Jg) - R.log_weight(X, bg, eg, Jg); Lg = X[:, :nl]; L2 = X2[:, :nl]
                logi = R.log_weight(L2, *lad[s]['logical']) - R.log_weight(Lg, *lad[s]['logical']); worst = max(worst, float(np.abs(full - logi).max()))
        f3.append(worst); print('TARGET', target, 'F2', f2[-1], 'F3', worst, flush=True)
        # A: invariance of the CF step on an exact product-rung ensemble
        Astar, massB = P41.basin_star(lad, k, pos); ex, _ = P42.exact_stats(lad, k, Astar, pos)
        ens = P42.sample_ensemble(lad, k, N_INV, np.random.default_rng(np.random.SeedSequence([43, target, 0])))
        before = [[b.copy() for b in ph] for ph in ens]
        after, cfacc = cf_step(lad, [[b.copy() for b in ph] for ph in ens], k, idx, ng, np.random.default_rng(np.random.SeedSequence([43, target, 1])), sets, pos_map)
        moved = []
        for stage, phys in (('before', before), ('after', after)):
            for s in range(len(lad)):
                o, _, _ = P42.observed(P42.logical(phys[s], idx, ng, nl), Astar, pos)
                for stat in ('h', 'B', 'hA'):
                    inv_tests.append({'target': target, 'stage': stage, 'rung': s, 'stat': stat, 'obs': o[stat], 'exact': ex[s][stat], 'z': P42.zscore(o[stat], ex[s][stat], N_INV)})
        for s in range(len(lad)):
            _, _, b0 = P42.observed(P42.logical(before[s], idx, ng, nl), Astar, pos); _, _, b1 = P42.observed(P42.logical(after[s], idx, ng, nl), Astar, pos); moved.append(int((b0 != b1).sum()))
        inv_desc[target] = {'cf_acceptance': {f'{a}_{b}': v for (a, b), v in cfacc.items()}, 'basin_changes': moved, 'massB': massB}
        print('INV', target, 'max|z|', round(max(abs(x['z']) for x in inv_tests if x['target'] == target), 3), 'basin_changes', moved, flush=True)
    fixtures_ok = bool(f1['ok'] and all(f2) and all(v <= 1e-12 for v in f3) and lean[0])
    rows = []
    if fixtures_ok and not any(abs(x['z']) > Z_INV for x in inv_tests):
        for target, t, w, S, pos, prow in tg:
            for k in range(KEYS):
                for arm in ('OLD', 'CF'):
                    r_ = run_one(th[t], w, S, target, k, arm, pos); rows.append(r_)
                    print('RUN', json.dumps({a: (round(v, 4) if isinstance(v, float) else v) for a, v in r_.items() if a in ('target', 'k', 'arm', 'mean', 'z', 'rhat', 'ess', 'converged', 'frac_B', 'crossings', 'cf_acc', 'seconds')}), flush=True)
    verdict, cal = decide(fixtures_ok, inv_tests, rows, 4*2*KEYS)
    summ = {}
    for tgt in (0, 1, 2, 3):
        for arm in ('OLD', 'CF'):
            rr = [x for x in rows if x['target'] == tgt and x['arm'] == arm]
            if rr:
                summ[f'{tgt}{arm}'] = {'zbar': float(np.mean([x['z'] for x in rr])), 'max_abs_z': float(max(abs(x['z']) for x in rr)), 'n_conv': sum(x['converged'] for x in rr),
                                       'mean_est': float(np.mean([x['mean'] for x in rr])), 'oracle': rr[0]['oracle'], 'frac_B': float(np.mean([x.get('frac_B', np.nan) for x in rr])),
                                       'crossings_mean': float(np.mean([x.get('crossings', np.nan) for x in rr])), 'seconds_mean': float(np.mean([x['seconds'] for x in rr]))}
    out = {'spec_commit': SPEC, 'F1': f1, 'F2': f2, 'F3_max_abs': f3, 'F4': {'ok': lean[0], 'exit': lean[1]}, 'inv_tests': inv_tests, 'inv_max_abs_z': max((abs(x['z']) for x in inv_tests), default=None),
           'inv_desc': inv_desc, 'rows': rows, 'summary': summ, 'calibrated_per_target': cal, 'verdict': verdict, 'wall_seconds': time.monotonic() - t0, 'cost_usd_modal': 0.}
    (ROOT/'.p43_results.json').write_text(json.dumps(out, indent=1, default=str))
    mlflow.set_tracking_uri(tracking_uri()); mlflow.set_experiment(Q.EXPERIMENT)
    with mlflow.start_run(run_name='p43-cluster-flip') as run:
        mlflow.set_tags({'stage': 'pindaan43-p43', 'execution_tier': 'thrml_simulator', 'device_class': 'cpu_gpu_simulator', 'verdict': verdict, 'semcor_read': 'false', 'pw_eval_read': 'false'})
        log_contract(mlflow, RunContract('thrml_simulator', 'cpu_gpu_simulator', 'P43 exact cluster-flip MH move for leaf basins (local THRML + host move)', 'logP~ = sum b s + sum J s s (gadget)', '{-1,+1} spins; r(h=+1)',
                     'beta = 1; kappa ladder 1,.7,.5,.35,.25', 'gadget pt_state + per-cue cluster flip after each segment; 200 warm + 1000 segments', 43, 'reconstructed P40 seed-17 theta (pw4_* only)', '3 hard + 1 easy posterior x 20 keys; invariance N=50,000',
                     'gadget k=2 43 spins, k=1 22 spins', 'post hoc windows; CF is a host move, not native chip Gibbs; local simulator', chain_count=32, burn_in=WARM, sample_count=N_SEG), {'verdict': verdict})
        mlflow.log_dict(out, 'results.json'); mlflow.log_artifact(str(ROOT/'scripts'/'run_p43.py'), 'source_snapshot'); mlflow.log_artifact(str(ROOT/'theory'/'P43ClusterFlip.lean'), 'lean')
        print('RUN_ID', run.info.run_id)
    print('VERDICT', verdict, json.dumps(cal), json.dumps({a: {'zbar': round(v['zbar'], 3), 'max': round(v['max_abs_z'], 2), 'conv': v['n_conv']} for a, v in summ.items()}))


if __name__ == '__main__':
    main()
