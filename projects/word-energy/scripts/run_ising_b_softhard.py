"""Pindaan 19: soft vs hard responsibility surrogate for IB2 on P17 data (spec frozen in commit 49c971a).

For each held-out position j:  q_j(h) = softmax_h[log rho_w(h) + sum_{i!=j} log p(c_i|w,h)]   (stop_gradient)
  L_j = -sum_h qt_j(h) [log rho_w(h) + log p(c_j|w,h)];  soft: qt = q;  hard: qt = one-hot(argmax q), ties -> h=+1 (z=0).
Normalisation as the original loss (mean over valid j, then mean over windows). Everything else is the P17 IB2 recipe.

Commands (project root, .venv python):
  train-all-local      60 trainings (2 arms x 5 g x {pure, mixed} x 3 seeds) locally; skips names already FINISHED
  decide               evaluate and log the frozen decision run `ising-b-p19-decision`
"""
from pathlib import Path
import json, sys, tempfile, time
import mlflow, numpy as np
from mlflow.tracking import MlflowClient
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import run_ising_b_purity as P, run_ising_b_frozen as F
from scripts.run_sense_b import EXPERIMENT, PAIR_SEED
from scripts.run_ising_b import evaluate
from scripts.run_ising_b_shared import make_pairs, aucs, oracle_posterior, spurious_split
from scripts.audit_text8_canonical_evaluator import artifact_dir
from word_energy.ising.exact_training import _imports
from word_energy.sense_gate_training import SEEDS
from word_energy.shared_topics_training import UPDATES, peak_rss
from word_energy import ising_selector_b as IBm
from word_energy.tracking import RunContract, log_contract, sha256_file, tracking_uri

GENS, N_C, N_Q = P.GENS, P.N_C, P.N_Q; CONDS = ('pure', 'mixed'); ARMS = ('soft', 'hard'); STAGE = 'pindaan19'


def make_functions(arm):
    """IB2 functions with `loss` replaced by the responsibility surrogate (per_position_loss/posterior unchanged, so
    `evaluate` still reports the original leave-one-out CE)."""
    if arm not in ARMS:
        raise ValueError(arm)
    jax, jnp, _ = _imports(); f = dict(IBm.make_functions())

    def responsibilities(p, center, cues):
        l, mask = f['cue_logp'](p, center, cues); lr = f['log_prior'](p, center)          # l (B,Z,K), lr (B,Z)
        q = jax.nn.softmax((lr + l.sum(-1))[:, :, None] - l, axis=1)                      # (B,Z,K), posterior from other cues
        q = jax.lax.stop_gradient(q)
        if arm == 'hard':
            q = jax.nn.one_hot(jnp.argmax(q, axis=1), q.shape[1], axis=1, dtype=q.dtype)   # argmax -> first index on ties (z=0, h=+1)
        return q, l, lr, mask

    def surrogate_terms(p, center, cues):
        q, l, lr, mask = responsibilities(p, center, cues)
        return -(q*(lr[:, :, None] + l)).sum(1)*mask, mask                                 # (B,K)

    def loss(p, center, cues):
        lj, mask = surrogate_terms(p, center, cues); return jnp.mean(lj.sum(-1)/mask.sum(-1))

    f.update(loss=loss, responsibilities=responsibilities, surrogate_terms=surrogate_terms)
    return f


def run_name(arm, g, cond, seed):
    return f'ising-b-p19-{arm}-g{g}-{cond}-seed{seed}'


def jobs():
    return [(a, g, c, s) for g in GENS for c in CONDS for a in ARMS for s in SEEDS]


def train_local(arm, g, cond, seed):
    import platform
    jax, _, optax = _imports()
    data = P.generate17(g, cond); dh = P.data_hash(data); started = time.monotonic(); f = make_functions(arm)
    p0 = IBm.init_params(seed, N_C, N_Q, 'IB2')
    p, hist = F.optimise_masked(f, p0, data['train_center'], data['train_cues'], seed, started, F.grad_mask(p0, None))
    params = {k: np.asarray(v) for k, v in p.items()}; secs = time.monotonic() - started
    contract = RunContract('classical', 'cpu_gpu_simulator', f'Pindaan 19: IB2 trained with the {arm} responsibility surrogate, cond={cond}',
                           'score(c|w,h)=b_c+logsumexp_u[logq_c(u)+(a_w+h kappa_w).u]; loss = -sum_h qt(h)[log rho(h)+log p(c_j|h)], q from other cues (stop-grad)',
                           'selector h in {-1,+1}; leaf spins {-1,+1}^6', 'beta=1 absorbed', f'exact enumeration; Adam .01 clip 5; {UPDATES} updates batch 128',
                           seed, dh, f'P17 synthetic generator g={g} cond={cond}: TRAIN only; holdout, PW and SemCor untouched',
                           'star: selector + k leaf blocks of 6 spins', 'classical float64 reference; local CPU')
    env = {'jax': jax.__version__, 'optax': optax.__version__, 'numpy': np.__version__, 'python': platform.python_version(), 'platform': platform.platform()}
    mlflow.set_tracking_uri(tracking_uri()); mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=run_name(arm, g, cond, seed)):
        mlflow.set_tags({'stage': STAGE, 'arm': arm, 'seed': str(seed), 'generator_seed': str(g), 'condition': cond, 'data_hash': dh,
                         'device_class': 'cpu_gpu_simulator', 'semcor_read': 'false'})
        with tempfile.TemporaryDirectory() as t:
            path = Path(t)/'checkpoint.npz'; np.savez_compressed(path, **params); sha = sha256_file(path); mlflow.log_artifact(str(path), 'results')
        out = {'checkpoint_sha256': sha, 'loss_first_last': [hist[0][0], hist[-1][0]], 'elapsed_seconds': secs, 'peak_rss_bytes': peak_rss()}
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
            raise SystemExit('projected > 30 min: stop and ask (spec P19.5)')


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
    """cells[(g, cond)] = {'oracle', 'soft', 'hard'} (seed-mean AUC_bal 50:50)."""
    gate = {(k, a): v[a] - .5 >= .5*(v['oracle'] - .5) for k, v in cells.items() for a in ARMS}
    dm = {g: cells[(g, 'mixed')]['hard'] - cells[(g, 'mixed')]['soft'] for g in GENS}
    dp = {g: cells[(g, 'pure')]['hard'] - cells[(g, 'pure')]['soft'] for g in GENS}
    n = lambda a, c: int(sum(gate[((g, c), a)] for g in GENS))
    d = {'delta_mixed': {str(g): v for g, v in dm.items()}, 'delta_pure': {str(g): v for g, v in dp.items()},
         'mean_delta_mixed': float(np.mean(list(dm.values()))), 'mean_delta_pure': float(np.mean(list(dp.values()))),
         'n_dm_pos': int(sum(v > 0 for v in dm.values())), 'n_dm_neg': int(sum(v < 0 for v in dm.values())),
         'pass': {f'{a}:{c}': n(a, c) for a in ARMS for c in CONDS}}
    if any(v['oracle'] < .90 for v in cells.values()):
        return 'generator_invalid', d
    if d['pass']['soft:pure'] < 4:
        return 'soft_surrogate_breaks', d
    if d['pass']['hard:pure'] < 4:
        return 'hard_breaks_pure', d
    mm, mp = d['mean_delta_mixed'], d['mean_delta_pure']
    if d['pass']['hard:mixed'] >= 4 and d['n_dm_pos'] >= 4 and mm >= .10 and mp >= -.02:
        return 'hard_rescues_mixed', d
    if d['n_dm_pos'] >= 4 and mm >= .05 and mp >= -.02:
        return 'hard_helps_mixed', d
    if abs(mm) < .03 and abs(mp) < .03:
        return 'no_hard_effect', d
    if d['n_dm_neg'] >= 4 and mm <= -.05:
        return 'hard_hurts_mixed', d
    return 'hard_soft_ambiguous', d


def usage_minority(post, data, centers):
    """Mean over centers of the fraction of EVAL windows whose posterior argmax is that center's minority component."""
    ec = data['eval_center']; out = []
    for w in centers:
        z = np.argmax(post[ec == w], 1); fr = float(np.mean(z == 0)); out.append(min(fr, 1 - fr))
    return float(np.mean(out))


def decide():
    mlflow.set_tracking_uri(tracking_uri()); client = MlflowClient(); exp = client.get_experiment_by_name(EXPERIMENT)
    cells, per, costs = {}, {}, []; fs = {a: make_functions(a) for a in ARMS}; fs['loo'] = IBm.make_functions()
    for g in GENS:
        for cond in CONDS:
            data = P.generate17(g, cond); dh = P.data_hash(data); ec, eu = data['eval_center'], data['eval_cues']; pairs = make_pairs(data)
            g50, g90 = list(range(10, 20)), list(range(20, 30)); oracle = oracle_posterior(data)
            rec = {'oracle_50_bal': float(np.mean([aucs(oracle, pairs, w)['bal'] for w in g50]))}
            for tag in ARMS + ('loo',):
                for s in SEEDS:
                    run, res, p = (P.load_checkpoint(client, exp, 'IB2', g, cond, s, dh) if tag == 'loo' else load(client, exp, tag, g, cond, s, dh))
                    post, ce, _ = evaluate(fs[tag], p, ec, eu); a = {w: aucs(post, pairs, w) for w in pairs}
                    m = {f'{nm}:{ty}': float(np.mean([a[w][ty] for w in ws])) for nm, ws in (('50:50', g50), ('90:10', g90)) for ty in ('bal', 'aa', 'bb')}
                    m.update(ce_orig=float(ce[ec < 30].mean()), spurious_orig=spurious_split(post, data, [0]), usage_minority_10_19=usage_minority(post, data, g50),
                             kappa_0_9=float(np.mean(np.linalg.norm(p['kappa'][:10], axis=1))), kappa_10_19=float(np.mean(np.linalg.norm(p['kappa'][10:20], axis=1))))
                    rec[f'{tag}:{s}'] = m
                    if tag != 'loo':
                        costs.append(res['elapsed_seconds'])
            per[f'{g}:{cond}'] = rec
            cells[(g, cond)] = {'oracle': rec['oracle_50_bal'], **{t: float(np.mean([rec[f'{t}:{s}']['50:50:bal'] for s in SEEDS])) for t in ARMS + ('loo',)}}
    verdict, d = decide_rule(cells)
    mean = lambda tag, cond, key: float(np.mean([per[f'{g}:{cond}'][f'{tag}:{s}'][key] for g in GENS for s in SEEDS]))
    desc = {f'{tag}_{k}_{cond}': mean(tag, cond, k) for tag in ARMS + ('loo',) for cond in CONDS
            for k in ('50:50:bal', '90:10:bal', '90:10:aa', '90:10:bb', 'ce_orig', 'spurious_orig', 'usage_minority_10_19', 'kappa_0_9', 'kappa_10_19')}
    desc['soft_minus_loo_by_g'] = {f'{g}:{c}': cells[(g, c)]['soft'] - cells[(g, c)]['loo'] for g in GENS for c in CONDS}
    desc['cost_seconds_total'] = float(sum(costs)); desc['cost_seconds_max'] = float(max(costs))
    result = {'verdict': verdict, 'decision': d, 'cells': {f'{g}:{c}': v for (g, c), v in cells.items()}, 'descriptive': desc, 'per_cell': per}
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name='ising-b-p19-decision') as run:
        mlflow.set_tags({'stage': STAGE, 'semcor_read': 'false', 'training': 'none', 'verdict': verdict})
        log_contract(mlflow, RunContract('classical', 'cpu_gpu_simulator', 'Pindaan 19 soft vs hard responsibility decision (evaluation only)',
                     '1 - TV selector posterior similarity; R3 gate (i)', 'selector h in {-1,+1}', 'beta=1 absorbed', 'exact enumeration', PAIR_SEED,
                     ','.join(sorted({P.data_hash(P.generate17(g, c)) for g in GENS for c in CONDS})), 'P17 synthetic EVAL windows (pure, mixed)',
                     'star selector + leaf blocks', 'classical reference only; generator is unit of analysis (5 clusters)'), {'verdict': verdict})
        mlflow.log_dict(result, 'results.json'); mlflow.log_artifact(str(Path(__file__)), 'source_snapshot')
        print('RUN', run.info.run_id); print(json.dumps({'verdict': verdict, 'decision': d, 'cells': result['cells'], 'descriptive': desc}, indent=1))


if __name__ == '__main__':
    {'train-all-local': train_all, 'decide': decide}[sys.argv[1]]()
