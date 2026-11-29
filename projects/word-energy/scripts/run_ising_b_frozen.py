"""Pindaan 18: extra-center selector frozen (kappa = pi = 0 on centers 30-69), P17 data (spec frozen in commit ec8d102).

Commands (project root, .venv python):
  train-all-local      45 IB2s-fx trainings locally (skips names already FINISHED in MLflow)
  decide               evaluate and log the frozen decision run `ising-b-p18-decision`
"""
from pathlib import Path
import json, sys, tempfile, time
import mlflow, numpy as np
from mlflow.tracking import MlflowClient
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import run_ising_b_purity as P
from scripts.run_sense_b import EXPERIMENT, PAIR_SEED
from scripts.run_ising_b import evaluate
from scripts.run_ising_b_shared import make_pairs, aucs, oracle_posterior, spurious_split
from scripts.audit_text8_canonical_evaluator import artifact_dir
from word_energy.ising.exact_training import _imports
from word_energy.sense_gate_training import BATCH, CLIP, LR, SEEDS, batches
from word_energy.shared_topics_training import UPDATES, TIME_LIMIT_S, MEM_LIMIT, peak_rss, model
from word_energy import ising_selector_b as IBm
from word_energy.tracking import RunContract, log_contract, sha256_file, tracking_uri

GENS, CONDS, N_C, N_Q = P.GENS, P.CONDS, P.N_C, P.N_Q; STAGE = 'pindaan18'; FROZEN = slice(30, 70)


def init_fx(seed):
    _, jnp, _ = _imports(); p = IBm.init_params(seed, N_C, N_Q, 'IB2')
    p['kappa'] = p['kappa'].at[FROZEN].set(0.); p['pi'] = p['pi'].at[FROZEN].set(0.)
    return p


def grad_mask(p, frozen=FROZEN):
    """1 everywhere except kappa/pi rows of the frozen centers (frozen=None gives an all-ones mask)."""
    _, jnp, _ = _imports(); m = {k: jnp.ones_like(v) for k, v in p.items()}
    if frozen is not None:
        m['kappa'] = m['kappa'].at[frozen].set(0.); m['pi'] = m['pi'].at[frozen].set(0.)
    return m


def optimise_masked(f, p, center, cues, seed, started, mask, updates=UPDATES, time_limit=TIME_LIMIT_S):
    """optimise_portable with gradients multiplied by `mask` before global clipping and Adam."""
    jax, jnp, optax = _imports(); order = batches(len(center), seed, updates)
    opt = optax.chain(optax.clip_by_global_norm(CLIP), optax.adam(LR)); st = opt.init(p)

    @jax.jit
    def step(p, st, c, u):
        value, gr = jax.value_and_grad(f['loss'])(p, c, u); gr = jax.tree_util.tree_map(lambda g, m: g*m, gr, mask)
        upd, st = opt.update(gr, st, p)
        return optax.apply_updates(p, upd), st, value, optax.global_norm(gr)
    hist = []
    for u in range(updates):
        p, st, value, norm = step(p, st, jnp.asarray(center[order[u]]), jnp.asarray(cues[order[u]]))
        row = (float(value), float(norm))
        if not np.isfinite(row).all():
            raise FloatingPointError('non-finite training value')
        hist.append(row)
        if (u + 1) % 500 == 0 and (peak_rss() > MEM_LIMIT or time.monotonic() - started > time_limit):
            raise RuntimeError('compute budget exceeded')
    return p, hist


def run_name(g, cond, seed):
    return f'ising-b-p18-IB2fx-g{g}-{cond}-seed{seed}'


def jobs():
    return [(g, c, s) for g in GENS for c in CONDS for s in SEEDS]


def train_local(g, cond, seed):
    import platform, os
    jax, _, optax = _imports()
    data = P.generate17(g, cond); dh = P.data_hash(data); started = time.monotonic(); f = IBm.make_functions(); p0 = init_fx(seed)
    p, hist = optimise_masked(f, p0, data['train_center'], data['train_cues'], seed, started, grad_mask(p0))
    params = {k: np.asarray(v) for k, v in p.items()}; secs = time.monotonic() - started
    frozen_max = float(max(np.abs(params['kappa'][FROZEN]).max(), np.abs(params['pi'][FROZEN]).max()))
    if frozen_max != 0.0:
        raise ValueError('frozen parameters moved')
    contract = RunContract('classical', 'cpu_gpu_simulator', f'Pindaan 18: IB2 with extra-center selector frozen (kappa=pi=0 on 30-69), cond={cond}',
                           'score(c|w,h)=b_c+logsumexp_u[logq_c(u)+(a_w+h kappa_w).u]; loss = leave-one-out held-out-cue CE',
                           'selector h in {-1,+1}; leaf spins {-1,+1}^6', 'beta=1 absorbed', f'exact enumeration; Adam .01 clip 5; {UPDATES} updates batch 128; masked grads',
                           seed, dh, f'P17 synthetic generator g={g} cond={cond}: TRAIN only; holdout, PW and SemCor untouched',
                           'star: selector + k leaf blocks of 6 spins', 'classical float64 reference; local CPU')
    env = {'jax': jax.__version__, 'optax': optax.__version__, 'numpy': np.__version__, 'python': platform.python_version(), 'platform': platform.platform()}
    mlflow.set_tracking_uri(tracking_uri()); mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=run_name(g, cond, seed)) as run:
        mlflow.set_tags({'stage': STAGE, 'arm': 'IB2fx', 'seed': str(seed), 'generator_seed': str(g), 'condition': cond, 'data_hash': dh,
                         'device_class': 'cpu_gpu_simulator', 'semcor_read': 'false'})
        with tempfile.TemporaryDirectory() as t:
            path = Path(t)/'checkpoint.npz'; np.savez_compressed(path, **params); sha = sha256_file(path); mlflow.log_artifact(str(path), 'results')
        out = {'checkpoint_sha256': sha, 'loss_first_last': [hist[0][0], hist[-1][0]], 'elapsed_seconds': secs, 'peak_rss_bytes': peak_rss(),
               'frozen_max_abs_after': frozen_max}
        log_contract(mlflow, contract, {'generator_seed': g, 'condition': cond, 'seed': seed, 'env': env, 'result': out, 'run_complete': True})
        for i in range(49, len(hist), 50):
            mlflow.log_metrics({'train_loss': hist[i][0], 'grad_norm': hist[i][1]}, step=i + 1)
        mlflow.log_dict(out, 'results.json'); mlflow.log_dict({'history': hist}, 'history.json'); mlflow.log_artifact(str(Path(__file__)), 'source_snapshot')
        print(json.dumps({'name': run_name(g, cond, seed), 'loss': out['loss_first_last'], 'seconds': round(secs, 1)}), flush=True)


def _done(client, exp):
    return {r.data.tags['mlflow.runName'] for r in client.search_runs([exp.experiment_id], f"tags.stage = '{STAGE}' and attributes.status = 'FINISHED'", max_results=1000)}


def train_all():
    client = MlflowClient(tracking_uri()); exp = client.get_experiment_by_name(EXPERIMENT); done = _done(client, exp); t0 = time.monotonic()
    for i, (g, c, s) in enumerate([j for j in jobs() if run_name(*j) not in done]):
        train_local(g, c, s)
        if i == 4 and (time.monotonic() - t0)/5*45 > 30*60:
            raise SystemExit('projected > 30 min: stop and ask before moving to Modal (spec 18.5)')


def load_fx(client, exp, g, cond, seed, dh):
    runs = client.search_runs([exp.experiment_id], f"tags.mlflow.runName = '{run_name(g, cond, seed)}' and attributes.status = 'FINISHED' and tags.stage = '{STAGE}'",
                              order_by=['start_time DESC'])
    if not runs or runs[0].data.tags.get('data_hash') != dh:
        raise ValueError(f'missing or hash mismatch {run_name(g, cond, seed)}')
    run = runs[0]; root = artifact_dir(client, run.info.run_id); res = json.loads((root/'results.json').read_text()); cp = root/'results/checkpoint.npz'
    if sha256_file(cp) != res['checkpoint_sha256']:
        raise ValueError('checkpoint hash mismatch')
    with np.load(cp) as z:
        return run, res, {k: z[k] for k in z.files}


def decide_rule(cells):
    """cells[(g, cond)] = {'oracle', 'ib'} for IB2s-fx."""
    gate = {k: v['ib'] - .5 >= .5*(v['oracle'] - .5) for k, v in cells.items()}
    delta = {g: cells[(g, 'pure')]['ib'] - cells[(g, 'mixed')]['ib'] for g in GENS}
    d = {'gate_i': {f'{g}:{c}': gate[(g, c)] for g, c in cells}, 'delta': {str(g): v for g, v in delta.items()},
         'mean_delta': float(np.mean(list(delta.values()))), 'n_delta_pos': int(sum(v > 0 for v in delta.values())),
         'pure_pass': int(sum(gate[(g, 'pure')] for g in GENS)), 'mixed_pass': int(sum(gate[(g, 'mixed')] for g in GENS))}
    if any(v['oracle'] < .90 for v in cells.values()):
        return 'generator_invalid', d
    if d['pure_pass'] < 4:
        return 'frozen_breaks_pure', d
    if len(GENS) - d['mixed_pass'] >= 4 and d['n_delta_pos'] == 5 and d['mean_delta'] >= .10:
        return 'gap_persists_frozen', d
    if d['mixed_pass'] >= 4 and abs(d['mean_delta']) < .05:
        return 'gap_vanishes_frozen', d
    if d['n_delta_pos'] >= 4 and d['mean_delta'] >= .05:
        return 'gap_reduced_frozen', d
    return 'frozen_ambiguous', d


def decide():
    mlflow.set_tracking_uri(tracking_uri()); client = MlflowClient(); exp = client.get_experiment_by_name(EXPERIMENT)
    cells, ref, per, costs = {}, {}, {}, []; f = IBm.make_functions()
    for g in GENS:
        for cond in CONDS:
            data = P.generate17(g, cond); dh = P.data_hash(data); ec, eu = data['eval_center'], data['eval_cues']; pairs = make_pairs(data)
            g50, g90 = list(range(10, 20)), list(range(20, 30)); oracle = oracle_posterior(data)
            rec = {'oracle_50_bal': float(np.mean([aucs(oracle, pairs, w)['bal'] for w in g50]))}
            for tag, loader in (('fx', lambda s: load_fx(client, exp, g, cond, s, dh)), ('p17', lambda s: P.load_checkpoint(client, exp, 'IB2', g, cond, s, dh))):
                for s in SEEDS:
                    run, res, p = loader(s); post, ce, _ = evaluate(f, p, ec, eu); a = {w: aucs(post, pairs, w) for w in pairs}
                    m = {f'{nm}:{ty}': float(np.mean([a[w][ty] for w in ws])) for nm, ws in (('50:50', g50), ('90:10', g90)) for ty in ('bal', 'aa', 'bb')}
                    m.update(ce_orig=float(ce[ec < 30].mean()), spurious_orig=spurious_split(post, data, [0]),
                             kappa_0_9=float(np.mean(np.linalg.norm(p['kappa'][:10], axis=1))), kappa_10_19=float(np.mean(np.linalg.norm(p['kappa'][10:20], axis=1))),
                             frozen_max_abs=float(max(np.abs(p['kappa'][30:]).max(), np.abs(p['pi'][30:]).max())))
                    rec[f'{tag}:{s}'] = m
                    if tag == 'fx':
                        costs.append(res['elapsed_seconds'])
            per[f'{g}:{cond}'] = rec
            cells[(g, cond)] = {'oracle': rec['oracle_50_bal'], 'ib': float(np.mean([rec[f'fx:{s}']['50:50:bal'] for s in SEEDS]))}
            ref[(g, cond)] = float(np.mean([rec[f'p17:{s}']['50:50:bal'] for s in SEEDS]))
    verdict, d = decide_rule(cells)
    mean = lambda tag, cond, key: float(np.mean([per[f'{g}:{cond}'][f'{tag}:{s}'][key] for g in GENS for s in SEEDS]))
    desc = {f'{tag}_{k}_{cond}': mean(tag, cond, k) for tag in ('fx', 'p17') for cond in CONDS
            for k in ('50:50:bal', '90:10:bal', '90:10:aa', '90:10:bb', 'ce_orig', 'spurious_orig', 'kappa_0_9', 'kappa_10_19')}
    desc['delta_fx_minus_delta_p17_by_g'] = {str(g): (cells[(g, 'pure')]['ib'] - cells[(g, 'mixed')]['ib']) - (ref[(g, 'pure')] - ref[(g, 'mixed')]) for g in GENS}
    desc['p75_fx_by_g'] = {str(g): cells[(g, 'p75')]['ib'] for g in GENS}
    desc['frozen_max_abs_all_fx'] = max(per[k][f'fx:{s}']['frozen_max_abs'] for k in per for s in SEEDS)
    desc['cost_seconds_total'] = float(sum(costs)); desc['cost_seconds_max'] = float(max(costs))
    result = {'verdict': verdict, 'decision': d, 'cells': {f'{g}:{c}': v for (g, c), v in cells.items()}, 'p17_ref': {f'{g}:{c}': v for (g, c), v in ref.items()},
              'descriptive': desc, 'per_cell': per}
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name='ising-b-p18-decision') as run:
        mlflow.set_tags({'stage': STAGE, 'semcor_read': 'false', 'training': 'none', 'verdict': verdict})
        log_contract(mlflow, RunContract('classical', 'cpu_gpu_simulator', 'Pindaan 18 frozen-extra-selector decision (evaluation only)',
                     '1 - TV selector posterior similarity; R3 gate (i)', 'selector h in {-1,+1}', 'beta=1 absorbed', 'exact enumeration', PAIR_SEED,
                     ','.join(sorted({P.data_hash(P.generate17(g, c)) for g in GENS for c in CONDS})), 'P17 synthetic EVAL windows', 'star selector + leaf blocks',
                     'classical reference only; generator is unit of analysis (5 clusters)'), {'verdict': verdict})
        mlflow.log_dict(result, 'results.json'); mlflow.log_artifact(str(Path(__file__)), 'source_snapshot')
        print('RUN', run.info.run_id); print(json.dumps({'verdict': verdict, 'decision': d, 'cells': result['cells'], 'p17_ref': result['p17_ref'], 'descriptive': desc}, indent=1))


if __name__ == '__main__':
    {'train-all-local': train_all, 'decide': decide}[sys.argv[1]]()
