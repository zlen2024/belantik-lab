"""Pindaan 20: oracle-prior control, pi frozen at 0 on all 70 centers (spec frozen in commit 25e2428).

Arms: loo0 (original leave-one-out objective; decisive) and hard0 (P19 hard surrogate; secondary), both with the pi
gradient multiplied by 0 before global clipping and Adam (optimise_masked). Everything else is the P17 IB2 recipe.

Commands (project root, .venv python):
  train-all-local      60 trainings (2 arms x 5 g x {pure, mixed} x 3 seeds); skips names already FINISHED
  decide               evaluate and log the frozen decision run `ising-b-p20-decision`
"""
from pathlib import Path
import json, sys, tempfile, time
import mlflow, numpy as np
from mlflow.tracking import MlflowClient
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import run_ising_b_purity as P, run_ising_b_frozen as F, run_ising_b_softhard as SH
from scripts.run_sense_b import EXPERIMENT, PAIR_SEED
from scripts.run_ising_b import evaluate
from scripts.run_ising_b_shared import make_pairs, aucs, oracle_posterior, spurious_split
from word_energy.ising.exact_training import _imports
from word_energy.sense_gate_training import SEEDS
from word_energy.shared_topics_training import UPDATES, peak_rss
from word_energy import ising_selector_b as IBm
from word_energy.tracking import RunContract, log_contract, sha256_file, tracking_uri

GENS, N_C, N_Q = P.GENS, P.N_C, P.N_Q; CONDS = ('pure', 'mixed'); ARMS = ('loo0', 'hard0'); STAGE = 'pindaan20'


def functions(arm):
    if arm == 'loo0':
        return IBm.make_functions()
    if arm == 'hard0':
        return SH.make_functions('hard')
    raise ValueError(arm)


def pi_mask(p):
    _, jnp, _ = _imports(); m = {k: jnp.ones_like(v) for k, v in p.items()}; m['pi'] = jnp.zeros_like(p['pi']); return m


def run_name(arm, g, cond, seed):
    return f'ising-b-p20-{arm}-g{g}-{cond}-seed{seed}'


def jobs():
    return [(a, g, c, s) for g in GENS for c in CONDS for a in ARMS for s in SEEDS]


def train_local(arm, g, cond, seed):
    import platform
    jax, _, optax = _imports()
    data = P.generate17(g, cond); dh = P.data_hash(data); started = time.monotonic(); f = functions(arm)
    p0 = IBm.init_params(seed, N_C, N_Q, 'IB2')
    p, hist = F.optimise_masked(f, p0, data['train_center'], data['train_cues'], seed, started, pi_mask(p0))
    params = {k: np.asarray(v) for k, v in p.items()}; secs = time.monotonic() - started
    pi_max = float(np.abs(params['pi']).max())
    if pi_max != 0.0:
        raise ValueError('pi moved')
    contract = RunContract('classical', 'cpu_gpu_simulator', f'Pindaan 20: IB2 {arm} with pi frozen at 0 (oracle-prior control), cond={cond}',
                           'score(c|w,h)=b_c+logsumexp_u[logq_c(u)+(a_w+h kappa_w).u]; ' + ('loss = leave-one-out held-out-cue CE' if arm == 'loo0' else 'loss = P19 hard surrogate'),
                           'selector h in {-1,+1}; leaf spins {-1,+1}^6', 'beta=1 absorbed', f'exact enumeration; Adam .01 clip 5; {UPDATES} updates batch 128; pi grad masked',
                           seed, dh, f'P17 synthetic generator g={g} cond={cond}: TRAIN only; holdout, PW and SemCor untouched',
                           'star: selector + k leaf blocks of 6 spins', 'classical float64 reference; local CPU; pi=0 is oracle information, not a method')
    env = {'jax': jax.__version__, 'optax': optax.__version__, 'numpy': np.__version__, 'python': platform.python_version(), 'platform': platform.platform()}
    mlflow.set_tracking_uri(tracking_uri()); mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=run_name(arm, g, cond, seed)):
        mlflow.set_tags({'stage': STAGE, 'arm': arm, 'seed': str(seed), 'generator_seed': str(g), 'condition': cond, 'data_hash': dh,
                         'device_class': 'cpu_gpu_simulator', 'semcor_read': 'false'})
        with tempfile.TemporaryDirectory() as t:
            path = Path(t)/'checkpoint.npz'; np.savez_compressed(path, **params); sha = sha256_file(path); mlflow.log_artifact(str(path), 'results')
        out = {'checkpoint_sha256': sha, 'loss_first_last': [hist[0][0], hist[-1][0]], 'elapsed_seconds': secs, 'peak_rss_bytes': peak_rss(), 'pi_max_abs_after': pi_max}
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
            raise SystemExit('projected > 30 min: stop and ask (spec P20.5)')


def load(client, exp, arm, g, cond, seed, dh):
    """P20 arms by run name; references: 'loo' (P17 IB2), 'soft'/'hard' (P19)."""
    if arm == 'loo':
        return P.load_checkpoint(client, exp, 'IB2', g, cond, seed, dh)
    if arm in ('soft', 'hard'):
        return SH.load(client, exp, arm, g, cond, seed, dh)
    runs = client.search_runs([exp.experiment_id], f"tags.mlflow.runName = '{run_name(arm, g, cond, seed)}' and attributes.status = 'FINISHED' and tags.stage = '{STAGE}'",
                              order_by=['start_time DESC'])
    if not runs or runs[0].data.tags.get('data_hash') != dh:
        raise ValueError(f'missing or hash mismatch {run_name(arm, g, cond, seed)}')
    from scripts.audit_text8_canonical_evaluator import artifact_dir
    run = runs[0]; root = artifact_dir(client, run.info.run_id); res = json.loads((root/'results.json').read_text()); cp = root/'results/checkpoint.npz'
    if sha256_file(cp) != res['checkpoint_sha256']:
        raise ValueError('checkpoint hash mismatch')
    with np.load(cp) as z:
        return run, res, {k: z[k] for k in z.files}


def decide_rule(cells):
    """cells[(g, cond)] = {'oracle', 'loo0', 'hard0', 'loo'} (seed-mean AUC_bal 50:50)."""
    gate = lambda v, a: v[a] - .5 >= .5*(v['oracle'] - .5)
    dpi = {g: cells[(g, 'mixed')]['loo0'] - cells[(g, 'mixed')]['loo'] for g in GENS}
    dh = {c: {g: cells[(g, c)]['hard0'] - cells[(g, c)]['loo0'] for g in GENS} for c in CONDS}
    d = {'delta_pi': {str(g): v for g, v in dpi.items()}, 'mean_delta_pi': float(np.mean(list(dpi.values()))),
         'n_dpi_pos': int(sum(v > 0 for v in dpi.values())),
         'pass': {f'{a}:{c}': int(sum(gate(cells[(g, c)], a) for g in GENS)) for a in ('loo0', 'hard0', 'loo') for c in CONDS},
         'delta_hard_vs_loo0': {c: {str(g): v for g, v in dh[c].items()} for c in CONDS},
         'mean_delta_hard_vs_loo0': {c: float(np.mean(list(dh[c].values()))) for c in CONDS}}
    mh, ph = d['mean_delta_hard_vs_loo0']['mixed'], d['mean_delta_hard_vs_loo0']['pure']
    d['secondary_reading'] = ('kredit hard membantu di bawah prior terkawal' if sum(v > 0 for v in dh['mixed'].values()) >= 4 and mh >= .05 and ph >= -.02
                              else 'kredit hard merugikan di bawah prior terkawal' if mh <= -.05 else 'tiada kesan kredit hard yang jelas')
    if any(v['oracle'] < .90 for v in cells.values()):
        return 'generator_invalid', d
    if d['pass']['loo0:pure'] < 4:
        return 'pi0_breaks_pure', d
    m = d['mean_delta_pi']
    if d['pass']['loo0:mixed'] >= 4 and d['n_dpi_pos'] >= 4 and m >= .10:
        return 'prior_runaway_supported', d
    if d['n_dpi_pos'] >= 4 and m >= .05:
        return 'prior_partial', d
    if abs(m) < .03:
        return 'prior_not_cause', d
    return 'prior_ambiguous', d


def decide():
    mlflow.set_tracking_uri(tracking_uri()); client = MlflowClient(); exp = client.get_experiment_by_name(EXPERIMENT)
    tags = ARMS + ('loo', 'soft', 'hard'); fs = {'loo0': functions('loo0'), 'hard0': functions('hard0'), 'loo': IBm.make_functions(),
                                                'soft': SH.make_functions('soft'), 'hard': SH.make_functions('hard')}
    cells, per, costs = {}, {}, []
    for g in GENS:
        for cond in CONDS:
            data = P.generate17(g, cond); dh = P.data_hash(data); ec, eu = data['eval_center'], data['eval_cues']; pairs = make_pairs(data)
            g50, g90 = list(range(10, 20)), list(range(20, 30))
            rec = {'oracle_50_bal': float(np.mean([aucs(oracle_posterior(data), pairs, w)['bal'] for w in g50]))}
            for tag in tags:
                for s in SEEDS:
                    run, res, p = load(client, exp, tag, g, cond, s, dh); post, ce, _ = evaluate(fs[tag], p, ec, eu); a = {w: aucs(post, pairs, w) for w in pairs}
                    m = {f'{nm}:{ty}': float(np.mean([a[w][ty] for w in ws])) for nm, ws in (('50:50', g50), ('90:10', g90)) for ty in ('bal', 'aa', 'bb')}
                    m.update(ce_orig=float(ce[ec < 30].mean()), spurious_orig=spurious_split(post, data, [0]), usage_minority_10_19=SH.usage_minority(post, data, g50),
                             kappa_0_9=float(np.mean(np.linalg.norm(p['kappa'][:10], axis=1))), kappa_10_19=float(np.mean(np.linalg.norm(p['kappa'][10:20], axis=1))),
                             pi_max_abs=float(np.abs(p['pi']).max()))
                    rec[f'{tag}:{s}'] = m
                    if tag in ARMS:
                        costs.append(res['elapsed_seconds'])
            per[f'{g}:{cond}'] = rec
            cells[(g, cond)] = {'oracle': rec['oracle_50_bal'], **{t: float(np.mean([rec[f'{t}:{s}']['50:50:bal'] for s in SEEDS])) for t in tags}}
    verdict, d = decide_rule(cells)
    mean = lambda tag, cond, key: float(np.mean([per[f'{g}:{cond}'][f'{tag}:{s}'][key] for g in GENS for s in SEEDS]))
    desc = {f'{tag}_{k}_{cond}': mean(tag, cond, k) for tag in tags for cond in CONDS
            for k in ('50:50:bal', '90:10:bal', '90:10:aa', '90:10:bb', 'ce_orig', 'spurious_orig', 'usage_minority_10_19', 'kappa_0_9', 'kappa_10_19')}
    desc['gap_pure_minus_mixed_loo0_by_g'] = {str(g): cells[(g, 'pure')]['loo0'] - cells[(g, 'mixed')]['loo0'] for g in GENS}
    desc['gap_pure_minus_mixed_loo_by_g'] = {str(g): cells[(g, 'pure')]['loo'] - cells[(g, 'mixed')]['loo'] for g in GENS}
    desc['pi_max_abs_all_p20'] = max(per[k][f'{a}:{s}']['pi_max_abs'] for k in per for a in ARMS for s in SEEDS)
    desc['cost_seconds_total'] = float(sum(costs)); desc['cost_seconds_max'] = float(max(costs))
    result = {'verdict': verdict, 'decision': d, 'cells': {f'{g}:{c}': v for (g, c), v in cells.items()}, 'descriptive': desc, 'per_cell': per}
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name='ising-b-p20-decision') as run:
        mlflow.set_tags({'stage': STAGE, 'semcor_read': 'false', 'training': 'none', 'verdict': verdict})
        log_contract(mlflow, RunContract('classical', 'cpu_gpu_simulator', 'Pindaan 20 oracle-prior control decision (evaluation only)',
                     '1 - TV selector posterior similarity; R3 gate (i)', 'selector h in {-1,+1}', 'beta=1 absorbed', 'exact enumeration', PAIR_SEED,
                     ','.join(sorted({P.data_hash(P.generate17(g, c)) for g in GENS for c in CONDS})), 'P17 synthetic EVAL windows (pure, mixed)',
                     'star selector + leaf blocks', 'classical reference only; pi=0 is oracle information, not a method; generator is unit (5 clusters)'), {'verdict': verdict})
        mlflow.log_dict(result, 'results.json'); mlflow.log_artifact(str(Path(__file__)), 'source_snapshot')
        print('RUN', run.info.run_id); print(json.dumps({'verdict': verdict, 'decision': d, 'cells': result['cells'], 'descriptive': desc}, indent=1))


if __name__ == '__main__':
    {'train-all-local': train_all, 'decide': decide}[sys.argv[1]]()
