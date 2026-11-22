"""Pindaan 9 trainer and R3 gate for model B (spec frozen in SENSE_MECHANISM_GATE_PROTOCOL.md Pindaan 9, commit c1ec606).

Usage:
  run_sense_b.py train ARM SEED DATA_RUN   ARM in B2/B1/B1w; DATA_RUN = R3 synthetic or pw3b pseudoword windows
  run_sense_b.py r3 DATA_RUN [eval-only]   train 3 arms x seeds 17/29/43 on the synthetic data, then apply the R3 gate
Training: 6000 updates, batch 128 windows, Adam .01, clip 5, CPU; stop if > 1800 s or > 2 GiB.
R3 gate (frozen), in >= 2/3 seeds:
  (i)  two-sense 50:50 group: macro AUC_bal(B2) - .5 >= .5 (macro AUC_bal(oracle) - .5)
  (ii) two-sense groups: mean over targets of EVAL held-out-cue CE, B2 < B1w
  (iii) B1 gives AUC .5 exactly on every target (all seeds).
Pairs are drawn once (seed 20261130, independent of every model) and reused by every arm, seed and the oracle.
"""
from pathlib import Path
import json, subprocess, sys, tempfile, time
import mlflow, numpy as np
from mlflow.tracking import MlflowClient
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts.audit_text8_canonical_evaluator import artifact_dir
from scripts.run_ising_corrected_joint import peak_working_set
from scripts.validate_pseudoword_auc import auc, sample_pairs, tv_sim
from scripts.validate_pseudoword_v3b import sample_typed
from word_energy.ising.exact_training import _imports
from word_energy.sense_gate_training import BATCH, CLIP, LR, SEEDS, batches
from word_energy.sense_mixture_b import ARMS_B, init_params, make_functions
from word_energy.tracking import RunContract, log_contract, sha256_file, tracking_uri

EXPERIMENT = 'word-energy-sense-mechanism-gate'; UPDATES = 6000; PAIR_SEED = 20261130
FAMILIES = {'sense_b_synthetic': 'r3', 'pseudoword_train_windows': 'r4'}


def load(client, data_run):
    run = client.get_run(data_run); fam = run.data.tags.get('model_family')
    if run.info.status != 'FINISHED' or fam not in FAMILIES:
        raise ValueError('not a finished B data run')
    root = artifact_dir(client, data_run); cfg = json.loads((root/'config.json').read_text())
    with np.load(root/'dataset/windows.npz', allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    from word_energy.text8_development import sha_array
    if any(sha_array(data[k]) != h for k, h in cfg['hashes'].items()):
        raise ValueError('data hash mismatch')
    n_c, n_q = (cfg['n_centers'], cfg['n_cues']) if fam == 'sense_b_synthetic' else (2000, 2000)
    return data, cfg, FAMILIES[fam], n_c, n_q


def train(arm, seed, data_run):
    if arm not in ARMS_B or seed not in SEEDS:
        raise ValueError('arm or seed outside the frozen set')
    jax, jnp, optax = _imports()
    if jax.default_backend() != 'cpu':
        raise ValueError('CPU required')
    started = time.monotonic(); client = MlflowClient(tracking_uri()); data, cfg, stage, n_c, n_q = load(client, data_run)
    K, d = ARMS_B[arm]; f = make_functions(); p = init_params(seed, n_c, n_q, K, d)
    center, cues = data['train_center'], data['train_cues']; order = batches(len(center), seed, UPDATES)
    first = (jnp.asarray(center[order[0]]), jnp.asarray(cues[order[0]]))
    val, g = jax.value_and_grad(f['loss'])(p, *first); rng = np.random.default_rng(0)
    v = {k: jnp.asarray(rng.normal(size=np.shape(x))) for k, x in p.items()}; eps = 1e-5
    fd = (float(f['loss']({k: p[k] + eps*v[k] for k in p}, *first)) - float(f['loss']({k: p[k] - eps*v[k] for k in p}, *first)))/(2*eps)
    ad = float(sum(jnp.vdot(g[k], v[k]) for k in p)); np.testing.assert_allclose(ad, fd, rtol=1e-5, atol=1e-9)
    opt = optax.chain(optax.clip_by_global_norm(CLIP), optax.adam(LR)); st = opt.init(p)

    @jax.jit
    def step(p, st, c, u):
        value, gr = jax.value_and_grad(f['loss'])(p, c, u); upd, st = opt.update(gr, st, p)
        return optax.apply_updates(p, upd), st, value, optax.global_norm(gr)
    config = {'arm': arm, 'K': K, 'd': d, 'seed': seed, 'data_run': data_run, 'stage': stage, 'updates': UPDATES, 'batch': BATCH, 'lr': LR, 'clip': CLIP,
              'n_centers': n_c, 'n_cues': n_q, 'preflight': {'initial_loss': float(val), 'fd': fd, 'ad': ad}, 'semcor_read': False,
              'versions': {'jax': jax.__version__, 'optax': optax.__version__, 'numpy': np.__version__}}
    contract = RunContract('classical', 'cpu_gpu_simulator', f'model B arm {arm} (K={K}, d={d})',
                           'mixture: rho_w(z) prod p(c|w,z), p(c|w,z)=softmax(e_c.t_wz+b_c); loss = leave-one-out held-out-cue CE (nats)',
                           'categorical components and cue ids', 'not applicable (normalised probabilities)', 'exact sum over K components; Adam .01 clip 5',
                           seed, data_run, f'{stage}: train windows of {data_run}; holdout and SemCor untouched', 'no graph', 'classical reference for Pindaan 9 B; not Ising')
    mlflow.set_tracking_uri(tracking_uri()); mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=f'sense-b-{stage}-{arm}-seed{seed}') as run:
        mlflow.set_tags({'stage': f'pindaan9-{stage}', 'arm': arm, 'seed': str(seed), 'data_run': data_run, 'semcor_read': 'false'})
        log_contract(mlflow, contract, config); hist = []
        for u in range(UPDATES):
            p, st, value, norm = step(p, st, jnp.asarray(center[order[u]]), jnp.asarray(cues[order[u]]))
            row = (float(value), float(norm))
            if not np.isfinite(row).all():
                raise FloatingPointError('non-finite training value')
            hist.append(row)
            if (u + 1) % 50 == 0:
                mlflow.log_metrics({'train_loss': row[0], 'grad_norm': row[1]}, step=u + 1)
                if peak_working_set() > 2*1024**3 or time.monotonic() - started > 1800:
                    raise RuntimeError('compute budget exceeded')
        with tempfile.TemporaryDirectory() as t:
            path = Path(t)/'checkpoint.npz'; np.savez_compressed(path, **{k: np.asarray(x) for k, x in p.items()})
            sha = sha256_file(path); mlflow.log_artifact(str(path), 'results')
        res = {'checkpoint_sha256': sha, 'loss_first_last': [hist[0][0], hist[-1][0]], 'loss_last100_mean': float(np.mean([h[0] for h in hist[-100:]])),
               'elapsed_seconds': time.monotonic() - started, 'peak_working_set_bytes': int(peak_working_set())}
        config.update(result=res, run_complete=True); log_contract(mlflow, contract, config)
        mlflow.log_dict(res, 'results.json'); mlflow.log_dict({'history': hist}, 'history.json')
        for fpath in (Path(__file__), ROOT/'word_energy/sense_mixture_b.py'):
            mlflow.log_artifact(str(fpath), 'source_snapshot')
        print(json.dumps({'run': run.info.run_id, 'arm': arm, 'seed': seed, 'loss': res['loss_first_last'], 'seconds': res['elapsed_seconds']}), flush=True)


def latest_checkpoint(client, exp, name, data_run):
    run = client.search_runs([exp.experiment_id], f"tags.mlflow.runName = '{name}' and attributes.status = 'FINISHED'", order_by=['start_time DESC'])[0]
    if run.data.tags.get('data_run') != data_run:
        raise ValueError(f'{name} not trained on {data_run}')
    root = artifact_dir(client, run.info.run_id); res = json.loads((root/'results.json').read_text()); cp = root/'results/checkpoint.npz'
    if sha256_file(cp) != res['checkpoint_sha256']:
        raise ValueError('checkpoint hash mismatch')
    with np.load(cp) as z:
        return run.info.run_id, {k: z[k] for k in z.files}


def eval_model(p, data, f, jnp):
    """Per-window EVAL quantities: posterior, held-out-cue CE, selector-off CE."""
    import jax
    P = {k: jnp.asarray(v) for k, v in p.items()}; c, u = jnp.asarray(data['eval_center']), jnp.asarray(data['eval_cues'])
    post = np.asarray(f['posterior'](P, c, u)); lj, mask = f['per_position_loss'](P, c, u)
    ce = np.asarray(lj.sum(-1)/mask.sum(-1))
    l, _ = f['cue_logp'](P, c, u); lr = jax.nn.log_softmax(P['pi'][c], axis=-1)
    off = -jax.scipy.special.logsumexp(lr[:, :, None] + l, axis=1)*mask
    return post, ce, np.asarray(off.sum(-1)/mask.sum(-1))


def r3(data_run, do_train=True):
    if do_train:
        for seed in SEEDS:
            for arm in ARMS_B:
                if subprocess.call([sys.executable, str(Path(__file__)), 'train', arm, str(seed), data_run], cwd=ROOT):
                    raise SystemExit(f'training failed {arm} {seed}')
    _, jnp, _ = _imports(); f = make_functions(); mlflow.set_tracking_uri(tracking_uri()); client = MlflowClient()
    exp = client.get_experiment_by_name(EXPERIMENT); data, cfg, stage, n_c, n_q = load(client, data_run)
    if stage != 'r3':
        raise ValueError('r3 needs the synthetic data run')
    ec, eu, es, ed = data['eval_center'], data['eval_cues'], data['eval_sense'], data['eval_doc']; group = data['group']
    lo = np.log(data['true_dist']); lpv = np.log(np.maximum(data['true_prev'], 1e-300))
    ol = lpv[ec] + np.stack([np.where(eu >= 0, lo[ec, s][np.arange(len(ec))[:, None], np.maximum(eu, 0)], 0).sum(1) for s in range(2)], 1)
    oracle = np.exp(ol - ol.max(1, keepdims=True)); oracle /= oracle.sum(1, keepdims=True)
    rng = np.random.default_rng(PAIR_SEED); pairs = {}
    for w in range(n_c):
        if group[w] == 0:
            continue
        idx = np.flatnonzero(ec == w); o = es[idx]; pairs[w] = (idx, sample_pairs(o, ed[idx], rng), sample_typed(o, ed[idx], rng))

    def aucs(P, w):
        idx, (same, diff), (aa, bb, ab) = pairs[w]; Q = P[idx]; dd = tv_sim(Q, ab)
        return {'bal': auc(tv_sim(Q, same), tv_sim(Q, diff)), 'aa': auc(tv_sim(Q, aa), dd), 'bb': auc(tv_sim(Q, bb), dd)}
    o_auc = {w: aucs(oracle, w) for w in pairs}; models = {}; per_seed = {}
    for seed in SEEDS:
        for arm in ARMS_B:
            rid, p = latest_checkpoint(client, exp, f'sense-b-r3-{arm}-seed{seed}', data_run); post, ce, off = eval_model(p, data, f, jnp)
            rec = {'run_id': rid, 'auc': {int(w): aucs(post, w) for w in pairs},
                   'ce_by_target': [float(ce[ec == w].mean()) for w in range(n_c)], 'ce_selector_off_by_target': [float(off[ec == w].mean()) for w in range(n_c)],
                   'usage_comp0_by_target': [float(post[ec == w, 0].mean()) for w in range(n_c)]}
            if arm == 'B2':
                t = p['t']; rec['cos_t1_t2_by_target'] = [float(t[w, 0]@t[w, 1]/np.linalg.norm(t[w, 0])/np.linalg.norm(t[w, 1])) for w in range(n_c)]
                ss = []
                for w in np.flatnonzero(group == 0):
                    Q = post[ec == w]; i = rng.integers(len(Q), size=400); j = rng.integers(len(Q), size=400); ss.append(float((.5*np.abs(Q[i] - Q[j]).sum(1)).mean()))
                rec['single_sense_mean_pair_tv'] = float(np.mean(ss))
                rec['two_sense_mean_pair_tv'] = float(np.mean([1 - np.r_[tv_sim(post[pairs[w][0]], pairs[w][1][0]), tv_sim(post[pairs[w][0]], pairs[w][1][1])].mean() for w in pairs]))
            models[f'{arm}:{seed}'] = rec
        g50 = [w for w in pairs if group[w] == 1]; two = list(pairs)
        b2 = models[f'B2:{seed}']; b1w = models[f'B1w:{seed}']
        m_b2 = float(np.mean([b2['auc'][w]['bal'] for w in g50])); m_or = float(np.mean([o_auc[w]['bal'] for w in g50]))
        ce_d = float(np.mean([b1w['ce_by_target'][w] - b2['ce_by_target'][w] for w in two]))
        per_seed[seed] = {'B2_auc_bal_50': m_b2, 'oracle_auc_bal_50': m_or, 'gate_i': m_b2 - .5 >= .5*(m_or - .5),
                          'ce_B1w_minus_B2_two_sense': ce_d, 'gate_ii': ce_d > 0,
                          'B1_all_half': all(abs(v - .5) < 1e-12 for w in pairs for v in models[f'B1:{seed}']['auc'][w].values())}
    groups = {'50:50': [w for w in pairs if group[w] == 1], '90:10': [w for w in pairs if group[w] == 2]}
    table = {}
    for gname, ws in groups.items():
        for ty in ('bal', 'aa', 'bb'):
            table[f'{gname}:{ty}'] = {'oracle': float(np.mean([o_auc[w][ty] for w in ws])),
                                      **{arm: [float(np.mean([models[f'{arm}:{s}']['auc'][w][ty] for w in ws])) for s in SEEDS] for arm in ARMS_B}}
    gate = {'i_seeds': int(sum(v['gate_i'] for v in per_seed.values())), 'ii_seeds': int(sum(v['gate_ii'] for v in per_seed.values())),
            'iii': all(v['B1_all_half'] for v in per_seed.values())}
    gate['R3_pass'] = gate['i_seeds'] >= 2 and gate['ii_seeds'] >= 2 and gate['iii']
    result = {'data_run': data_run, 'gate': gate, 'per_seed': {str(k): v for k, v in per_seed.items()}, 'auc_table': table, 'models': models,
              'decision': 'proceed to R4 (pseudoword)' if gate['R3_pass'] else 'b_cannot_recover_known_senses: critic checkpoint, R4 not run'}
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name='sense-b-r3-gate') as run:
        mlflow.set_tags({'stage': 'pindaan9-r3', 'semcor_read': 'false', 'training': 'none'})
        log_contract(mlflow, RunContract('classical', 'cpu_gpu_simulator', 'Pindaan 9 R3 gate (model B on synthetic known senses)', 'held-out-cue CE; 1 - TV posterior similarity',
                     'categorical components', 'not applicable', 'exact sum over K', PAIR_SEED, data_run, 'synthetic 600/300 per center', 'no graph', 'classical reference only'),
                     {'gate': gate})
        mlflow.log_dict(result, 'results.json'); mlflow.log_artifact(str(Path(__file__)), 'source_snapshot')
        print('RUN', run.info.run_id); print(json.dumps({'gate': gate, 'per_seed': result['per_seed'], 'auc_table': table}, indent=1))


if __name__ == '__main__':
    if sys.argv[1] == 'train':
        train(sys.argv[2], int(sys.argv[3]), sys.argv[4])
    elif sys.argv[1] == 'r3':
        r3(sys.argv[2], do_train=sys.argv[3:] != ['eval-only'])
