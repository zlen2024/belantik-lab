"""Pindaan 21: non-oracle prior warm-up on new generators (spec frozen in commit defc4f5).

Arms (all leave-one-out objective, P10 recipe): loo (pi free), loo_pi0 (pi gradient 0 throughout; oracle control),
loo_warm (pi gradient 0 for updates 1-3000, then free; Adam state is not reset). Generators 20261221-25, P17 structure.

Commands (project root, .venv python):
  train-all-local      90 trainings; skips names already FINISHED; stops if projected > 30 min
  decide               evaluate and log the frozen decision run `ising-b-p21-decision`
"""
from pathlib import Path
import json, sys, tempfile, time
import mlflow, numpy as np
from mlflow.tracking import MlflowClient
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import run_ising_b_purity as P, run_ising_b_softhard as SH
from scripts.run_sense_b import EXPERIMENT, PAIR_SEED
from scripts.run_ising_b import evaluate
from scripts.run_ising_b_shared import make_pairs, aucs, oracle_posterior, spurious_split
from scripts.audit_text8_canonical_evaluator import artifact_dir
from word_energy.ising.exact_training import _imports
from word_energy.sense_gate_training import BATCH, CLIP, LR, SEEDS, batches
from word_energy.shared_topics_training import UPDATES, TIME_LIMIT_S, MEM_LIMIT, peak_rss
from word_energy import ising_selector_b as IBm
from word_energy.tracking import RunContract, log_contract, sha256_file, tracking_uri

GENS = (20261221, 20261222, 20261223, 20261224, 20261225); CONDS = ('pure', 'mixed'); ARMS = ('loo', 'loo_pi0', 'loo_warm')
N_C, N_Q = P.N_C, P.N_Q; STAGE = 'pindaan21'; WARM = 3000


def pi_frozen_until(arm):
    return {'loo': 0, 'loo_pi0': UPDATES, 'loo_warm': WARM}[arm]


def masks(p):
    _, jnp, _ = _imports(); on = {k: jnp.ones_like(v) for k, v in p.items()}; off = dict(on); off['pi'] = jnp.zeros_like(p['pi']); return on, off


def optimise_sched(f, p, center, cues, seed, started, frozen_until, updates=UPDATES, time_limit=TIME_LIMIT_S):
    """optimise_masked with the pi mask switched off->on at update `frozen_until` (mask is a step argument; one Adam state)."""
    jax, jnp, optax = _imports(); order = batches(len(center), seed, updates)
    opt = optax.chain(optax.clip_by_global_norm(CLIP), optax.adam(LR)); st = opt.init(p); on, off = masks(p)

    @jax.jit
    def step(p, st, c, u, mask):
        value, gr = jax.value_and_grad(f['loss'])(p, c, u); gr = jax.tree_util.tree_map(lambda g, m: g*m, gr, mask)
        upd, st = opt.update(gr, st, p)
        return optax.apply_updates(p, upd), st, value, optax.global_norm(gr)
    hist = []
    for u in range(updates):
        p, st, value, norm = step(p, st, jnp.asarray(center[order[u]]), jnp.asarray(cues[order[u]]), off if u < frozen_until else on)
        row = (float(value), float(norm))
        if not np.isfinite(row).all():
            raise FloatingPointError('non-finite training value')
        hist.append(row)
        if (u + 1) % 500 == 0 and (peak_rss() > MEM_LIMIT or time.monotonic() - started > time_limit):
            raise RuntimeError('compute budget exceeded')
    return p, hist


def clip_rates(hist):
    n = np.array([h[1] for h in hist]); return {'clip_frac_1_3000': float(np.mean(n[:WARM] > CLIP)), 'clip_frac_3001_6000': float(np.mean(n[WARM:] > CLIP))}


def run_name(arm, g, cond, seed):
    return f'ising-b-p21-{arm}-g{g}-{cond}-seed{seed}'


def jobs():
    return [(a, g, c, s) for g in GENS for c in CONDS for a in ARMS for s in SEEDS]


def train_local(arm, g, cond, seed):
    import platform
    jax, _, optax = _imports()
    data = P.generate17(g, cond); dh = P.data_hash(data); started = time.monotonic(); f = IBm.make_functions()
    p0 = IBm.init_params(seed, N_C, N_Q, 'IB2')
    p, hist = optimise_sched(f, p0, data['train_center'], data['train_cues'], seed, started, pi_frozen_until(arm))
    params = {k: np.asarray(v) for k, v in p.items()}; secs = time.monotonic() - started
    if arm == 'loo_pi0' and float(np.abs(params['pi']).max()) != 0.0:
        raise ValueError('pi moved')
    contract = RunContract('classical', 'cpu_gpu_simulator', f'Pindaan 21: IB2 {arm} (pi frozen for the first {pi_frozen_until(arm)} updates), cond={cond}',
                           'score(c|w,h)=b_c+logsumexp_u[logq_c(u)+(a_w+h kappa_w).u]; loss = leave-one-out held-out-cue CE',
                           'selector h in {-1,+1}; leaf spins {-1,+1}^6', 'beta=1 absorbed', f'exact enumeration; Adam .01 clip 5; {UPDATES} updates batch 128; scheduled pi mask',
                           seed, dh, f'P17-structure synthetic generator g={g} (new seed) cond={cond}: TRAIN only; holdout, PW and SemCor untouched',
                           'star: selector + k leaf blocks of 6 spins', 'classical float64 reference; local CPU' + ('; pi=0 is oracle information' if arm == 'loo_pi0' else ''))
    env = {'jax': jax.__version__, 'optax': optax.__version__, 'numpy': np.__version__, 'python': platform.python_version(), 'platform': platform.platform()}
    mlflow.set_tracking_uri(tracking_uri()); mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=run_name(arm, g, cond, seed)):
        mlflow.set_tags({'stage': STAGE, 'arm': arm, 'seed': str(seed), 'generator_seed': str(g), 'condition': cond, 'data_hash': dh,
                         'device_class': 'cpu_gpu_simulator', 'semcor_read': 'false'})
        with tempfile.TemporaryDirectory() as t:
            path = Path(t)/'checkpoint.npz'; np.savez_compressed(path, **params); sha = sha256_file(path); mlflow.log_artifact(str(path), 'results')
        out = {'checkpoint_sha256': sha, 'loss_first_last': [hist[0][0], hist[-1][0]], 'elapsed_seconds': secs, 'peak_rss_bytes': peak_rss(), **clip_rates(hist)}
        log_contract(mlflow, contract, {'arm': arm, 'generator_seed': g, 'condition': cond, 'seed': seed, 'env': env, 'result': out, 'run_complete': True})
        for i in range(49, len(hist), 50):
            mlflow.log_metrics({'train_loss': hist[i][0], 'grad_norm': hist[i][1]}, step=i + 1)
        mlflow.log_dict(out, 'results.json'); mlflow.log_dict({'history': hist}, 'history.json'); mlflow.log_artifact(str(Path(__file__)), 'source_snapshot')
        print(json.dumps({'name': run_name(arm, g, cond, seed), 'loss': out['loss_first_last'], 'seconds': round(secs, 1)}), flush=True)


def _done(client, exp):
    return {r.data.tags['mlflow.runName'] for r in client.search_runs([exp.experiment_id], f"tags.stage = '{STAGE}' and attributes.status = 'FINISHED'", max_results=1000)}


def train_all():
    client = MlflowClient(tracking_uri()); exp = client.get_experiment_by_name(EXPERIMENT); done = _done(client, exp); t0 = time.monotonic()
    todo = [j for j in jobs() if run_name(*j) not in done]
    for i, j in enumerate(todo):
        train_local(*j)
        if i == 4 and (time.monotonic() - t0)/5*len(todo) > 30*60:
            raise SystemExit(f'projected {(time.monotonic() - t0)/5*len(todo)/60:.0f} min > 30 min: stop and ask (spec P21.5)')


def load(client, exp, arm, g, cond, seed, dh):
    runs = client.search_runs([exp.experiment_id], f"tags.mlflow.runName = '{run_name(arm, g, cond, seed)}' and attributes.status = 'FINISHED' and tags.stage = '{STAGE}'",
                              order_by=['start_time DESC'])
    if not runs or runs[0].data.tags.get('data_hash') != dh:
        raise ValueError(f'missing or hash mismatch {run_name(arm, g, cond, seed)}')
    run = runs[0]; root = artifact_dir(client, run.info.run_id); res = json.loads((root/'results.json').read_text()); cp = root/'results/checkpoint.npz'
    if sha256_file(cp) != res['checkpoint_sha256']:
        raise ValueError('checkpoint hash mismatch')
    with np.load(cp) as z:
        return run, res, {k: z[k] for k in z.files}


def decide_rule(cells):
    """cells[(g, cond)] = {'oracle', 'loo', 'loo_pi0', 'loo_warm', 'loo_90', 'loo_warm_90'} (seed means; *_90 = AUC_bal 90:10)."""
    gate = lambda v, a: v[a] - .5 >= .5*(v['oracle'] - .5)
    n = lambda a, c: int(sum(gate(cells[(g, c)], a) for g in GENS))
    dw = {g: cells[(g, 'mixed')]['loo_warm'] - cells[(g, 'mixed')]['loo'] for g in GENS}
    dpi = {g: cells[(g, 'mixed')]['loo_pi0'] - cells[(g, 'mixed')]['loo'] for g in GENS}
    cost = {g: float(np.mean([cells[(g, c)]['loo_warm_90'] - cells[(g, c)]['loo_90'] for c in CONDS])) for g in GENS}
    d = {'delta_warm': {str(g): v for g, v in dw.items()}, 'mean_delta_warm': float(np.mean(list(dw.values()))), 'n_dw_pos': int(sum(v > 0 for v in dw.values())),
         'delta_pi0': {str(g): v for g, v in dpi.items()}, 'mean_delta_pi0': float(np.mean(list(dpi.values()))),
         'cost_90': {str(g): v for g, v in cost.items()}, 'mean_cost_90': float(np.mean(list(cost.values()))),
         'pass': {f'{a}:{c}': n(a, c) for a in ARMS for c in CONDS}}
    d['fraction_of_oracle_benefit'] = d['mean_delta_warm']/d['mean_delta_pi0'] if d['mean_delta_pi0'] != 0 else None
    if any(v['oracle'] < .90 for v in cells.values()):
        return 'generator_invalid', d
    if d['pass']['loo_pi0:mixed'] < 4 or d['pass']['loo:mixed'] > 1:
        return 'p20_not_replicated', d
    if d['pass']['loo_warm:pure'] < 4:
        return 'warm_breaks_pure', d
    m = d['mean_delta_warm']
    if d['pass']['loo_warm:mixed'] >= 4 and d['n_dw_pos'] >= 4 and m >= .10:
        return ('nonoracle_prior_works' if d['mean_cost_90'] >= -.05 else 'nonoracle_works_with_cost'), d
    if d['n_dw_pos'] >= 4 and m >= .05:
        return 'nonoracle_partial', d
    if abs(m) < .03:
        return 'nonoracle_no_effect', d
    return 'nonoracle_ambiguous', d


def decide():
    mlflow.set_tracking_uri(tracking_uri()); client = MlflowClient(); exp = client.get_experiment_by_name(EXPERIMENT); f = IBm.make_functions()
    sig = lambda x: 1/(1 + np.exp(-x)); cells, per, costs = {}, {}, []
    for g in GENS:
        for cond in CONDS:
            data = P.generate17(g, cond); dh = P.data_hash(data); ec, eu = data['eval_center'], data['eval_cues']; pairs = make_pairs(data)
            g50, g90 = list(range(10, 20)), list(range(20, 30)); oracle = oracle_posterior(data)
            rec = {'oracle_50_bal': float(np.mean([aucs(oracle, pairs, w)['bal'] for w in g50]))}
            for a in ARMS:
                for s in SEEDS:
                    run, res, p = load(client, exp, a, g, cond, s, dh); post, ce, _ = evaluate(f, p, ec, eu); au = {w: aucs(post, pairs, w) for w in pairs}
                    m = {f'{nm}:{ty}': float(np.mean([au[w][ty] for w in ws])) for nm, ws in (('50:50', g50), ('90:10', g90)) for ty in ('bal', 'aa', 'bb')}
                    m.update(ce_orig=float(ce[ec < 30].mean()), spurious_orig=spurious_split(post, data, [0]), usage_minority_10_19=SH.usage_minority(post, data, g50),
                             prior_skew_10_19=float(np.mean(np.abs(sig(p['pi'][10:20]) - .5))),
                             prior_major_20_29=float(np.mean(np.maximum(sig(p['pi'][20:30]), 1 - sig(p['pi'][20:30])))),
                             kappa_0_9=float(np.mean(np.linalg.norm(p['kappa'][:10], axis=1))), kappa_10_19=float(np.mean(np.linalg.norm(p['kappa'][10:20], axis=1))),
                             clip_frac_1_3000=res['clip_frac_1_3000'], clip_frac_3001_6000=res['clip_frac_3001_6000'])
                    rec[f'{a}:{s}'] = m; costs.append(res['elapsed_seconds'])
            per[f'{g}:{cond}'] = rec
            cells[(g, cond)] = {'oracle': rec['oracle_50_bal'], **{a: float(np.mean([rec[f'{a}:{s}']['50:50:bal'] for s in SEEDS])) for a in ARMS},
                                **{f'{a}_90': float(np.mean([rec[f'{a}:{s}']['90:10:bal'] for s in SEEDS])) for a in ARMS}}
    verdict, d = decide_rule(cells)
    mean = lambda a, cond, key: float(np.mean([per[f'{g}:{cond}'][f'{a}:{s}'][key] for g in GENS for s in SEEDS]))
    desc = {f'{a}_{k}_{cond}': mean(a, cond, k) for a in ARMS for cond in CONDS
            for k in ('50:50:bal', '90:10:bal', '90:10:aa', '90:10:bb', 'ce_orig', 'spurious_orig', 'usage_minority_10_19', 'prior_skew_10_19',
                      'prior_major_20_29', 'kappa_0_9', 'kappa_10_19', 'clip_frac_1_3000', 'clip_frac_3001_6000')}
    desc['cost_seconds_total'] = float(sum(costs)); desc['cost_seconds_max'] = float(max(costs))
    result = {'verdict': verdict, 'decision': d, 'cells': {f'{g}:{c}': v for (g, c), v in cells.items()}, 'descriptive': desc, 'per_cell': per}
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name='ising-b-p21-decision') as run:
        mlflow.set_tags({'stage': STAGE, 'semcor_read': 'false', 'training': 'none', 'verdict': verdict})
        log_contract(mlflow, RunContract('classical', 'cpu_gpu_simulator', 'Pindaan 21 non-oracle prior warm-up decision (evaluation only)',
                     '1 - TV selector posterior similarity; R3 gate (i)', 'selector h in {-1,+1}', 'beta=1 absorbed', 'exact enumeration', PAIR_SEED,
                     ','.join(sorted({P.data_hash(P.generate17(g, c)) for g in GENS for c in CONDS})), 'new P17-structure synthetic EVAL windows (pure, mixed)',
                     'star selector + leaf blocks', 'classical reference only; generator is unit (5 clusters); one warm-up length only'), {'verdict': verdict})
        mlflow.log_dict(result, 'results.json'); mlflow.log_artifact(str(Path(__file__)), 'source_snapshot')
        print('RUN', run.info.run_id); print(json.dumps({'verdict': verdict, 'decision': d, 'cells': result['cells'], 'descriptive': desc}, indent=1))


if __name__ == '__main__':
    {'train-all-local': train_all, 'decide': decide}[sys.argv[1]]()
