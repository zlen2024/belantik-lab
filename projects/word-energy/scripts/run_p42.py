"""Pindaan 42 / P42 (spec frozen in commit d2290a5): one-segment invariance audit of the gadget PT sampler. Local only (Modal USD 0).
  .venv/Scripts/python scripts/run_p42.py
Ensembles of N independent product-rung states drawn from the exact rung laws; one THRML Gibbs segment per rung (same program as
run_p41.pt_state / run_z1gpt.pt_gadget), then the PT swap at parity 0 or 1 (same accept rule). Index 0 of the ladder = cold rung (kappa 1).
"""
from pathlib import Path
import json, math, sys, time
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import run_r5_thrml as R, run_r5b_pt as B, run_z1g as Z, run_z1gpt as G, run_p38 as Q, run_p41 as P41

SPEC = 'd2290a5'; N = 50_000; CHUNK = 10_000; Z_MAX = 4.04; A_STEPS = (1, 10)
TARGETS = [(1, 5, 150, [53, 1716], 1), (2, 5, 150, [1716], 0), (3, 6, 444, [56, 1285], 1)]


def make_steps(lad, k):
    """Per-rung jitted, vmapped one-segment Gibbs program (identical construction to pt_state)."""
    jax, jnp, _ = R._imports()
    from thrml import Block, SpinNode, SamplingSchedule, sample_states
    from thrml.models import IsingEBM, IsingSamplingProgram
    idx = Z.gadget_blocks(k, lad[0]['n_aux']); ng = len(lad[0]['gadget'][0]); seg = SamplingSchedule(n_warmup=B.SWEEPS, n_samples=1, steps_per_sample=1); steps = []
    for s in range(len(lad)):
        bg, eg, Jg = lad[s]['gadget']; nodes = [SpinNode() for _ in range(ng)]
        model = IsingEBM(nodes, [(nodes[u], nodes[v]) for u, v in eg], jnp.asarray(bg), jnp.asarray(Jg), jnp.array(1.0))
        blocks = [Block([nodes[i] for i in blk]) for blk in idx]; prog = IsingSamplingProgram(model, blocks, [])
        steps.append(jax.jit(jax.vmap(lambda i, kk, prog=prog, blocks=blocks: [x[-1] for x in sample_states(kk, prog, seg, i, [], blocks)])))
    return steps, idx, ng


def gibbs(steps, phys, key):
    """One segment on every rung, key split per rung exactly as pt_state; chunked over the ensemble (keys split once per rung)."""
    jax, jnp, _ = R._imports(); out = []
    for s in range(len(steps)):
        key, kr = jax.random.split(key); n = phys[s][0].shape[0]; ks = jax.random.split(kr, n); res = [[] for _ in phys[s]]
        for a in range(0, n, CHUNK):
            st = steps[s]([jnp.asarray(b[a:a + CHUNK]) for b in phys[s]], ks[a:a + CHUNK])
            for b, x in enumerate(st):
                res[b].append(np.array(x))
        out.append([np.concatenate(r) for r in res])
    return out, key


def logical(phys_s, idx, ng, nl):
    return B.to_spins(phys_s, idx, ng)[:, :nl]


def swap(lad, phys, parity, rng, idx, ng, nl):
    """PT swap at one parity, same rule as pt_state (logical energies, all blocks swapped). Returns new phys and acceptance per pair."""
    phys = [[b.copy() for b in p] for p in phys]; S = [logical(phys[s], idx, ng, nl) for s in range(len(lad))]; acc = {}
    for i in range(parity, len(lad) - 1, 2):
        Li, Lj = lad[i]['logical'], lad[i + 1]['logical']; n = S[i].shape[0]
        pa = B.accept_prob(B.energy(S[i], *Li), B.energy(S[i + 1], *Lj), B.energy(S[i + 1], *Li), B.energy(S[i], *Lj)); sw = rng.random(n) < pa; acc[i] = float(sw.mean())
        for b in range(len(idx)):
            a_, c_ = phys[i][b].copy(), phys[i + 1][b].copy(); phys[i][b][sw], phys[i + 1][b][sw] = c_[sw], a_[sw]
        Si, Sj = S[i].copy(), S[i + 1].copy(); S[i][sw], S[i + 1][sw] = Sj[sw], Si[sw]
    return phys, acc


def sample_ensemble(lad, k, n, rng, Astar=None, pos=None):
    """n independent states per rung from the exact rung law (gadget marginal), aux from their conditional; optionally conditioned on A."""
    idx = Z.gadget_blocks(k, lad[0]['n_aux']); nl = 1 + 6*k; out = []
    for s in range(len(lad)):
        b, e, J = lad[s]['logical']; Sg, lw = Z.logical_logweights(b, e, J, k, True); p = np.exp(lw - lw.max())
        if Astar is not None:
            p = p*((Sg[:, 1 + 6*pos:7 + 6*pos]@Astar) >= 0)
        p /= p.sum(); L = Sg[rng.choice(len(p), size=n, p=p)]
        bg, eg, Jg = lad[s]['gadget']; full = np.zeros((n, len(bg))); full[:, :nl] = L; field = np.zeros((n, len(bg)))
        for (u, v), j in zip(eg, Jg):
            if v >= nl:
                field[:, v] += j*L[:, u]
            elif u >= nl:
                field[:, u] += j*L[:, v]
        for a in range(nl, len(bg)):
            pa = 1/(1 + np.exp(-2*(bg[a] + field[:, a]))); full[:, a] = np.where(rng.random(n) < pa, 1., -1.)
        out.append([(full[:, blk] > 0) for blk in idx])
    return out


def exact_stats(lad, k, Astar, pos):
    """Per rung: P(h=+1), P(B), P(h=+1 and A), r_A, from the gadget-marginal law; plus the max diff to the non-gadget law (F3)."""
    out, f3 = [], 0.
    for s in range(len(lad)):
        b, e, J = lad[s]['logical']; Sg, lg = Z.logical_logweights(b, e, J, k, True); _, l0 = Z.logical_logweights(b, e, J, k, False)
        pg = np.exp(lg - lg.max()); pg /= pg.sum(); p0 = np.exp(l0 - l0.max()); p0 /= p0.sum(); f3 = max(f3, float(np.abs(pg - p0).max()))
        h = Sg[:, 0] > 0; inB = (Sg[:, 1 + 6*pos:7 + 6*pos]@Astar) < 0
        out.append({'h': float(pg[h].sum()), 'B': float(pg[inB].sum()), 'hA': float(pg[h & ~inB].sum()), 'rA': float(pg[h & ~inB].sum()/pg[~inB].sum())})
    return out, f3


def observed(L, Astar, pos):
    h = L[:, 0] > 0; inB = (L[:, 1 + 6*pos:7 + 6*pos]@Astar) < 0
    return {'h': float(h.mean()), 'B': float(inB.mean()), 'hA': float((h & ~inB).mean())}, h, inB


def zscore(obs, p, n):
    v = p*(1 - p)/n; return (obs - p)/math.sqrt(v) if v > 0 else (0. if obs == p else float('inf'))


N_TESTS = 184                     # Pindaan 45 E6: exact count with unique (target, stage, rung, stat) keys


def decide(fixtures_ok, tests):
    keys = {(t['target'], t['stage'], t['rung'], t['stat']) for t in tests}
    if not fixtures_ok or len(tests) != N_TESTS or len(keys) != N_TESTS or not all(np.isfinite(t['z']) for t in tests):
        return 'p42_invalid'
    if any(abs(t['z']) > Z_MAX for t in tests if t['stage'] == 'S0'):
        return 'p42_init_fail'
    if any(abs(t['z']) > Z_MAX for t in tests):
        return 'p42_drift'
    return 'p42_invariant'


def f2_check(th, lad, k, steps, idx, ng):
    """F2: replicate pt_state's first iteration (Gibbs on all rungs then swap parity 0) with make_steps/gibbs/swap; compare cold logical state."""
    jax, _, _ = R._imports(); nl = 1 + 6*k
    key0 = jax.random.fold_in(jax.random.key(42), 777); init_rng = np.random.default_rng(np.random.SeedSequence([42, 777, 1]))
    fn = P41.stationary_init(lad, k, init_rng); inits = [fn(s) for s in range(len(lad))]
    x, L, _ = P41.pt_state(lad, k, key0, np.random.default_rng(np.random.SeedSequence([42, 777])), 0, 1, lambda s: inits[s])
    key = key0
    for _ in range(len(lad)):
        key, _ki = jax.random.split(key)
    phys, key = gibbs(steps, [[b.copy() for b in p] for p in inits], key)
    phys, _ = swap(lad, phys, 0, np.random.default_rng(np.random.SeedSequence([42, 777])), idx, ng, nl)
    mine = logical(phys[0], idx, ng, nl).astype(np.int8)
    return bool(np.array_equal(mine, L[:, 0, :]))


def main():
    import mlflow
    from word_energy.tracking import RunContract, log_contract, tracking_uri
    jax, _, _ = R._imports(); t0 = time.monotonic(); th, diff, _, dinfo = P41.reconstruct()
    f1 = {'oracle_max_abs_diff': {t: diff[t] for t in (5, 6)}, 'keys_read': dinfo['keys_read'],
          'ok': max(diff[5], diff[6]) <= 1e-12 and sorted(dinfo['keys_read']) == ['pw4_center', 'pw4_cues']}
    print('F1', json.dumps(f1), flush=True)
    lean = (lambda r: (r.returncode == 0 and 'sorry' not in r.stdout + r.stderr, r.returncode))(
        __import__('subprocess').run(['lake', 'env', 'lean', 'P42Swap.lean'], cwd=ROOT/'theory', stdin=__import__('subprocess').DEVNULL, capture_output=True, text=True, timeout=900))
    print('F4', lean, flush=True)
    tests, desc, f2_all, f3_all = [], {}, [], []
    for target, t, w, S, pos in TARGETS:
        p = {a: np.asarray(v) for a, v in th[t].items()}; lad = G.gadget_ladder(p, w, S); k = len(S); nl = 1 + 6*k
        f, PP, _, _ = R.classical(p); orc = R.exact_posterior(f, PP, w, S); Astar, massB = P41.basin_star(lad, k, pos)
        ex, f3 = exact_stats(lad, k, Astar, pos); f3_all.append(f3 <= 1e-12 and abs(ex[0]['h'] - orc) <= 1e-12)
        steps, idx, ng = make_steps(lad, k); f2_all.append(f2_check(th[t], lad, k, steps, idx, ng))
        print('TARGET', target, 'oracle', orc, 'massB', massB, 'F2', f2_all[-1], 'F3', f3, flush=True)
        ens = sample_ensemble(lad, k, N, np.random.default_rng(np.random.SeedSequence([42, target, 0])))
        key = jax.random.fold_in(jax.random.fold_in(jax.random.key(42), target), 1)
        s1, _ = gibbs(steps, ens, key)
        s2, acc0 = swap(lad, s1, 0, np.random.default_rng(np.random.SeedSequence([42, target, 2])), idx, ng, nl)
        s3, acc1 = swap(lad, s1, 1, np.random.default_rng(np.random.SeedSequence([42, target, 3])), idx, ng, nl)
        moved = []
        for stage, phys in (('S0', ens), ('S1', s1), ('S2', s2), ('S3', s3)):
            for s in range(len(lad)):
                o, _, inB = observed(logical(phys[s], idx, ng, nl), Astar, pos)
                for stat in ('h', 'B', 'hA'):
                    tests.append({'target': target, 'stage': stage, 'rung': s, 'stat': stat, 'obs': o[stat], 'exact': ex[s][stat], 'z': zscore(o[stat], ex[s][stat], N)})
        for s in range(len(lad)):
            _, _, b0 = observed(logical(ens[s], idx, ng, nl), Astar, pos); _, _, b1 = observed(logical(s1[s], idx, ng, nl), Astar, pos); moved.append(int((b0 != b1).sum()))
        desc[target] = {'oracle': orc, 'massB_rung1': massB, 'exact': ex, 'acc_parity0': acc0, 'acc_parity1': acc1, 'basin_changes_after_S1': moved}
        if target in (1, 2):                                             # within-A test, full PT steps, cold rung
            ensA = sample_ensemble(lad, k, N, np.random.default_rng(np.random.SeedSequence([42, target, 10])), Astar, pos); phys = ensA
            for step in range(1, max(A_STEPS) + 1):
                kk = jax.random.fold_in(jax.random.fold_in(jax.random.key(42), target), 100 + step)
                phys, _ = gibbs(steps, phys, kk); phys, _ = swap(lad, phys, step % 2, np.random.default_rng(np.random.SeedSequence([42, target, 100 + step])), idx, ng, nl)
                if step in A_STEPS:
                    _, h, inB = observed(logical(phys[0], idx, ng, nl), Astar, pos); nA = int((~inB).sum()); obs = float(h[~inB].mean())
                    tests.append({'target': target, 'stage': f'A{step}', 'rung': 0, 'stat': 'rA', 'obs': obs, 'exact': ex[0]['rA'], 'z': zscore(obs, ex[0]['rA'], nA), 'n_A': nA, 'leak_B': int(inB.sum())})
        worst = max(tests[-(60 + (2 if target in (1, 2) else 0)):], key=lambda x: abs(x['z']))
        print('DONE', target, 'worst', json.dumps(worst), flush=True)
    fixtures_ok = bool(f1['ok'] and all(f2_all) and all(f3_all) and lean[0])
    verdict = decide(fixtures_ok, tests); fails = [x for x in tests if abs(x['z']) > Z_MAX]
    out = {'spec_commit': SPEC, 'F1': f1, 'F2': f2_all, 'F3': f3_all, 'F4': {'ok': lean[0], 'exit': lean[1]}, 'N': N, 'z_max': Z_MAX, 'n_tests': len(tests),
           'tests': tests, 'fails': fails, 'max_abs_z': max(abs(x['z']) for x in tests), 'descriptive': desc, 'verdict': verdict, 'wall_seconds': time.monotonic() - t0, 'cost_usd_modal': 0.}
    (ROOT/'.p42_results.json').write_text(json.dumps(out, indent=1, default=str))
    mlflow.set_tracking_uri(tracking_uri()); mlflow.set_experiment(Q.EXPERIMENT)
    with mlflow.start_run(run_name='p42-invariance') as run:
        mlflow.set_tags({'stage': 'pindaan42-p42', 'execution_tier': 'thrml_simulator', 'device_class': 'cpu_gpu_simulator', 'verdict': verdict, 'semcor_read': 'false', 'pw_eval_read': 'false'})
        log_contract(mlflow, RunContract('thrml_simulator', 'cpu_gpu_simulator', 'P42 one-segment invariance audit of gadget PT (local THRML)', 'logP~ = sum b s + sum J s s (gadget)', '{-1,+1} spins',
                     'beta = 1; kappa ladder 1,.7,.5,.35,.25', 'one Gibbs segment (2 sweeps) per rung + PT swap parity 0/1; within-A 10 PT steps', 42, 'reconstructed P40 seed-17 theta (pw4_* only)', 'N=50,000 exact product-rung states per target',
                     'gadget k=2 43 spins, k=1 22 spins', 'one step, three windows, two theta; exact init only for small graphs; local simulator', chain_count=N, burn_in=0, sample_count=1), {'verdict': verdict})
        mlflow.log_dict(out, 'results.json'); mlflow.log_artifact(str(ROOT/'scripts'/'run_p42.py'), 'source_snapshot'); mlflow.log_artifact(str(ROOT/'theory'/'P42Swap.lean'), 'lean')
        print('RUN_ID', run.info.run_id)
    print('VERDICT', verdict, 'n_tests', len(tests), 'max|z|', round(out['max_abs_z'], 3), 'fails', json.dumps(fails)[:1500])


if __name__ == '__main__':
    main()
