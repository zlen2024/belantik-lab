"""Pindaan 10 trainer and R3 gate for the Ising selector model IB (spec frozen in Pindaan 10, commit b5155ac).

Usage:
  run_ising_b.py train ARM SEED DATA_RUN   ARM in IB2 / IB1 / B1m; DATA_RUN = R3 synthetic or pw3b windows
  run_ising_b.py r3 DATA_RUN [eval-only]   train 3 arms x seeds 17/29/43 on synthetic data 949e3308..., apply the R3 gate
Training: 6000 updates, batch 128 windows, Adam .01, clip 5, CPU; stop if > 1800 s or > 2 GiB.
R3 gate (frozen), in >= 2/3 seeds:
  (i)  two-sense 50:50: macro AUC_bal(IB2) - .5 >= .5 (macro AUC_bal(oracle) - .5)
  (ii) two-sense groups: mean EVAL held-out-cue CE, IB2 < IB1
  (iii) IB1 gives AUC .5 exactly on every target (all seeds).
Same pair draw as B R3 (seed 20261130, model-independent). Descriptive: B2 (sense-b-r3-B2 checkpoints) and B1m.

Pindaan 11 (frozen in 39d7dbb), optimisation only; model code unchanged:
  run_ising_b.py train11 ARM SEED DATA_RUN   ARM in IB2ws / IB2wsk
  run_ising_b.py r311 DATA_RUN [eval-only]   train both arms x seeds 17/29/43, apply the R3 gate to each arm
  IB2ws : all params from the Pindaan 10 IB1 R3 checkpoint (same seed); kappa = Pindaan 10 IB2 init draw (.01 N); pi = 0.
  IB2wsk: same warm start; kappa = .5 N from SeedSequence([seed, 11, r]); R = 4 restarts; pick min full-TRAIN held-out-cue CE.
"""
from pathlib import Path
import json, subprocess, sys, tempfile, time
import mlflow, numpy as np
from mlflow.tracking import MlflowClient
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts.run_ising_corrected_joint import peak_working_set
from scripts.run_sense_b import EXPERIMENT, PAIR_SEED, UPDATES, latest_checkpoint, load
from scripts.validate_pseudoword_auc import auc, sample_pairs, tv_sim
from scripts.validate_pseudoword_v3b import sample_typed
from word_energy.ising.exact_training import _imports
from word_energy.sense_gate_training import BATCH, CLIP, LR, SEEDS, batches
from word_energy import ising_selector_b as IBm, sense_mixture_b as Bm
from word_energy.tracking import RunContract, log_contract, sha256_file, tracking_uri

ARMS = ('IB2', 'IB1', 'B1m'); B1M_DIM = 17
ARMS11 = ('IB2ws', 'IB2wsk'); WSK_RESTARTS = 4; WSK_SCALE = .5


def model(arm, seed, n_c, n_q):
    if arm in IBm.ARMS_IB:
        return IBm.make_functions(), IBm.init_params(seed, n_c, n_q, arm)
    if arm == 'B1m':
        return Bm.make_functions(), Bm.init_params(seed, n_c, n_q, 1, B1M_DIM)
    raise ValueError(arm)


def train(arm, seed, data_run):
    if arm not in ARMS or seed not in SEEDS:
        raise ValueError('arm or seed outside the frozen set')
    jax, jnp, optax = _imports()
    if jax.default_backend() != 'cpu':
        raise ValueError('CPU required')
    started = time.monotonic(); client = MlflowClient(tracking_uri()); data, cfg, stage, n_c, n_q = load(client, data_run)
    f, p = model(arm, seed, n_c, n_q); center, cues = data['train_center'], data['train_cues']; order = batches(len(center), seed, UPDATES)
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
    config = {'arm': arm, 'seed': seed, 'data_run': data_run, 'stage': stage, 'updates': UPDATES, 'batch': BATCH, 'lr': LR, 'clip': CLIP,
              'n_centers': n_c, 'n_cues': n_q, 'b1m_dim': B1M_DIM if arm == 'B1m' else None, 'preflight': {'initial_loss': float(val), 'fd': fd, 'ad': ad},
              'semcor_read': False, 'versions': {'jax': jax.__version__, 'optax': optax.__version__, 'numpy': np.__version__}}
    contract = RunContract('classical', 'cpu_gpu_simulator', f'Ising selector B arm {arm}',
                           'IB: score(c|w,h)=b_c+logsumexp_u[logq_c(u)+(a_w+h kappa_w).u], E_j=-(a+h kappa).u-L_c(u) (lower = more compatible); loss = leave-one-out held-out-cue CE',
                           'selector h in {-1,+1}; leaf spins {-1,+1}^6', 'beta=1 absorbed', 'exact enumeration of 2 x 64 states per cue; Adam .01 clip 5',
                           seed, data_run, f'{stage}: train windows of {data_run}; holdout and SemCor untouched',
                           'star: selector + k leaf blocks of 6 spins (internal couplings from cue code)', 'classical exact reference for Pindaan 10; softmax over cues is classical')
    mlflow.set_tracking_uri(tracking_uri()); mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=f'ising-b-{stage}-{arm}-seed{seed}') as run:
        mlflow.set_tags({'stage': f'pindaan10-{stage}', 'arm': arm, 'seed': str(seed), 'data_run': data_run, 'semcor_read': 'false'})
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
        for fpath in (Path(__file__), ROOT/'word_energy/ising_selector_b.py', ROOT/'word_energy/sense_mixture_b.py'):
            mlflow.log_artifact(str(fpath), 'source_snapshot')
        print(json.dumps({'run': run.info.run_id, 'arm': arm, 'seed': seed, 'loss': res['loss_first_last'], 'seconds': res['elapsed_seconds']}), flush=True)


def evaluate(f, p, center, cues, B=2048):
    """Posterior, held-out-cue CE and (if available) selector-off CE per window."""
    _, jnp, _ = _imports(); P = {k: jnp.asarray(v) for k, v in p.items()}; post, ce, off = [], [], []
    for a in range(0, len(center), B):
        c, u = jnp.asarray(center[a:a+B]), jnp.asarray(cues[a:a+B]); post.append(np.asarray(f['posterior'](P, c, u)))
        lj, mask = f['per_position_loss'](P, c, u); ce.append(np.asarray(lj.sum(-1)/mask.sum(-1)))
        off.append(np.asarray(f['selector_off_ce'](P, c, u)) if 'selector_off_ce' in f else ce[-1])
    return np.concatenate(post), np.concatenate(ce), np.concatenate(off)


def r3(data_run, do_train=True):
    if do_train:
        for seed in SEEDS:
            for arm in ARMS:
                if subprocess.call([sys.executable, str(Path(__file__)), 'train', arm, str(seed), data_run], cwd=ROOT):
                    raise SystemExit(f'training failed {arm} {seed}')
    mlflow.set_tracking_uri(tracking_uri()); client = MlflowClient(); exp = client.get_experiment_by_name(EXPERIMENT)
    data, cfg, stage, n_c, n_q = load(client, data_run)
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
        for arm in ARMS + ('B2',):
            if arm == 'B2':
                rid, p = latest_checkpoint(client, exp, f'sense-b-r3-B2-seed{seed}', data_run); f = Bm.make_functions()
            else:
                rid, p = latest_checkpoint(client, exp, f'ising-b-r3-{arm}-seed{seed}', data_run); f = model(arm, seed, n_c, n_q)[0]
            post, ce, off = evaluate(f, p, ec, eu)
            rec = {'run_id': rid, 'auc': {int(w): aucs(post, w) for w in pairs}, 'ce_by_target': [float(ce[ec == w].mean()) for w in range(n_c)],
                   'ce_selector_off_by_target': [float(off[ec == w].mean()) for w in range(n_c)],
                   'usage_dominant_by_target': [float(max(post[ec == w].mean(0))) for w in range(n_c)]}
            if arm == 'IB2':
                ss = []
                for w in np.flatnonzero(group == 0):
                    Q = post[ec == w]; i = rng.integers(len(Q), size=400); j = rng.integers(len(Q), size=400); ss.append(float((.5*np.abs(Q[i] - Q[j]).sum(1)).mean()))
                rec['single_sense_mean_pair_tv'] = float(np.mean(ss)); rec['kappa_norm_by_target'] = np.linalg.norm(p['kappa'], axis=1).tolist()
            models[f'{arm}:{seed}'] = rec
        g50 = [w for w in pairs if group[w] == 1]; two = list(pairs); ib2 = models[f'IB2:{seed}']; ib1 = models[f'IB1:{seed}']
        m_ib = float(np.mean([ib2['auc'][w]['bal'] for w in g50])); m_or = float(np.mean([o_auc[w]['bal'] for w in g50]))
        ce_d = float(np.mean([ib1['ce_by_target'][w] - ib2['ce_by_target'][w] for w in two]))
        per_seed[seed] = {'IB2_auc_bal_50': m_ib, 'oracle_auc_bal_50': m_or, 'gate_i': m_ib - .5 >= .5*(m_or - .5), 'ce_IB1_minus_IB2_two_sense': ce_d,
                          'gate_ii': ce_d > 0, 'IB1_all_half': all(abs(v - .5) < 1e-12 for w in pairs for v in ib1['auc'][w].values()),
                          'ce_B1m_minus_IB2_two_sense': float(np.mean([models[f'B1m:{seed}']['ce_by_target'][w] - ib2['ce_by_target'][w] for w in two])),
                          'ce_IB2_minus_B2_two_sense': float(np.mean([ib2['ce_by_target'][w] - models[f'B2:{seed}']['ce_by_target'][w] for w in two]))}
    groups = {'50:50': [w for w in pairs if group[w] == 1], '90:10': [w for w in pairs if group[w] == 2]}
    table = {f'{g}:{ty}': {'oracle': float(np.mean([o_auc[w][ty] for w in ws])),
                           **{arm: [float(np.mean([models[f'{arm}:{s}']['auc'][w][ty] for w in ws])) for s in SEEDS] for arm in ARMS + ('B2',)}}
             for g, ws in groups.items() for ty in ('bal', 'aa', 'bb')}
    gate = {'i_seeds': int(sum(v['gate_i'] for v in per_seed.values())), 'ii_seeds': int(sum(v['gate_ii'] for v in per_seed.values())),
            'iii': all(v['IB1_all_half'] for v in per_seed.values())}
    gate['R3_pass'] = gate['i_seeds'] >= 2 and gate['ii_seeds'] >= 2 and gate['iii']
    result = {'data_run': data_run, 'gate': gate, 'per_seed': {str(k): v for k, v in per_seed.items()}, 'auc_table': table, 'models': models,
              'decision': 'proceed to R4 (pseudoword)' if gate['R3_pass'] else 'ib_cannot_recover_known_senses: critic checkpoint, R4 not run'}
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name='ising-b-r3-gate') as run:
        mlflow.set_tags({'stage': 'pindaan10-r3', 'semcor_read': 'false', 'training': 'none'})
        log_contract(mlflow, RunContract('classical', 'cpu_gpu_simulator', 'Pindaan 10 R3 gate (Ising selector B on synthetic known senses)',
                     'held-out-cue CE; 1 - TV selector posterior similarity', 'selector h in {-1,+1}; leaf spins {-1,+1}^6', 'beta=1 absorbed',
                     'exact enumeration', PAIR_SEED, data_run, 'synthetic 600/300 per center', 'star selector + leaf blocks', 'classical reference only'), {'gate': gate})
        mlflow.log_dict(result, 'results.json'); mlflow.log_artifact(str(Path(__file__)), 'source_snapshot')
        print('RUN', run.info.run_id); print(json.dumps({'gate': gate, 'per_seed': result['per_seed'], 'auc_table': table}, indent=1))


# ---------------------------------------------------------------- Pindaan 11 (optimisation only)

def warm_params(ib1, seed, n_c, n_q, arm, r=0):
    """IB2 start from a trained IB1 checkpoint: every IB1 parameter copied; kappa per arm; pi = 0."""
    _, jnp, _ = _imports()
    if set(ib1) != {'biases', 'internal', 'b', 'a'}:
        raise ValueError('not an IB1 checkpoint')
    p = {k: jnp.asarray(np.array(v, dtype=np.float64)) for k, v in ib1.items()}
    if arm == 'IB2ws':
        kap = np.asarray(IBm.init_params(seed, n_c, n_q, 'IB2')['kappa'])         # the Pindaan 10 draw, .01 N
    elif arm == 'IB2wsk':
        kap = WSK_SCALE*np.random.default_rng(np.random.SeedSequence([seed, 11, r])).normal(size=(n_c, IBm.D))
    else:
        raise ValueError(arm)
    p['kappa'] = jnp.asarray(kap); p['pi'] = jnp.zeros(n_c, dtype=jnp.float64)
    return p


def select_restart(train_losses):
    """Index of the restart with the lowest full-TRAIN loss (ties -> smallest index). Reads TRAIN losses only."""
    v = np.asarray(train_losses, dtype=float)
    if v.ndim != 1 or not np.isfinite(v).all():
        raise ValueError('need finite TRAIN losses')
    return int(np.flatnonzero(v == v.min())[0])


def optimise(f, p, center, cues, seed, started):
    jax, jnp, optax = _imports(); order = batches(len(center), seed, UPDATES)
    opt = optax.chain(optax.clip_by_global_norm(CLIP), optax.adam(LR)); st = opt.init(p)

    @jax.jit
    def step(p, st, c, u):
        value, gr = jax.value_and_grad(f['loss'])(p, c, u); upd, st = opt.update(gr, st, p)
        return optax.apply_updates(p, upd), st, value, optax.global_norm(gr)
    hist = []
    for u in range(UPDATES):
        p, st, value, norm = step(p, st, jnp.asarray(center[order[u]]), jnp.asarray(cues[order[u]]))
        row = (float(value), float(norm))
        if not np.isfinite(row).all():
            raise FloatingPointError('non-finite training value')
        hist.append(row)
        if (u + 1) % 500 == 0 and (peak_working_set() > 2*1024**3 or time.monotonic() - started > 1800):
            raise RuntimeError('compute budget exceeded')
    return p, hist


def train11(arm, seed, data_run):
    if arm not in ARMS11 or seed not in SEEDS:
        raise ValueError('arm or seed outside the frozen set')
    jax, jnp, optax = _imports()
    if jax.default_backend() != 'cpu':
        raise ValueError('CPU required')
    client = MlflowClient(tracking_uri()); data, cfg, stage, n_c, n_q = load(client, data_run)
    if stage != 'r3':
        raise ValueError('Pindaan 11 covers R3 only')
    exp = client.get_experiment_by_name(EXPERIMENT); ib1_run, ib1 = latest_checkpoint(client, exp, f'ising-b-r3-IB1-seed{seed}', data_run)
    ib1_cost = json.loads((Path(client.download_artifacts(ib1_run, 'results.json'))).read_text())['elapsed_seconds']
    f = IBm.make_functions(); center, cues = data['train_center'], data['train_cues']; R = WSK_RESTARTS if arm == 'IB2wsk' else 1
    config = {'arm': arm, 'seed': seed, 'data_run': data_run, 'stage': stage, 'updates_per_restart': UPDATES, 'restarts': R, 'batch': BATCH, 'lr': LR,
              'clip': CLIP, 'kappa_init_scale': WSK_SCALE if arm == 'IB2wsk' else .01, 'warm_start_run': ib1_run,
              'warm_start_cost': {'ib1_updates': UPDATES, 'ib1_elapsed_seconds': ib1_cost}, 'selection': 'min full-TRAIN held-out-cue CE (EVAL unread)',
              'semcor_read': False, 'versions': {'jax': jax.__version__, 'optax': optax.__version__, 'numpy': np.__version__}}
    contract = RunContract('classical', 'cpu_gpu_simulator', f'Ising selector B arm {arm} (Pindaan 11 warm start from IB1)',
                           'IB: score(c|w,h)=b_c+logsumexp_u[logq_c(u)+(a_w+h kappa_w).u], E_j=-(a+h kappa).u-L_c(u) (lower = more compatible); loss = leave-one-out held-out-cue CE',
                           'selector h in {-1,+1}; leaf spins {-1,+1}^6', 'beta=1 absorbed', f'exact enumeration of 2 x 64 states per cue; Adam .01 clip 5; {R} restart(s)',
                           seed, data_run, f'{stage}: train windows of {data_run}; holdout and SemCor untouched',
                           'star: selector + k leaf blocks of 6 spins (internal couplings from cue code)', 'classical exact reference; optimisation-only amendment')
    mlflow.set_tracking_uri(tracking_uri()); mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=f'ising-b-r3-{arm}-seed{seed}') as run:
        mlflow.set_tags({'stage': 'pindaan11-r3', 'arm': arm, 'seed': str(seed), 'data_run': data_run, 'semcor_read': 'false', 'warm_start_run': ib1_run})
        log_contract(mlflow, contract, config); restarts = []
        with tempfile.TemporaryDirectory() as t:
            for r in range(R):
                started = time.monotonic(); p0 = warm_params(ib1, seed, n_c, n_q, arm, r)
                init_loss = float(np.mean(evaluate(f, p0, center, cues)[1]))
                p, hist = optimise(f, p0, center, cues, seed, started)
                train_loss = float(np.mean(evaluate(f, p, center, cues)[1]))
                path = Path(t)/f'restart{r}.npz'; np.savez_compressed(path, **{k: np.asarray(x) for k, x in p.items()})
                mlflow.log_artifact(str(path), 'results'); mlflow.log_dict({'history': hist}, f'history_restart{r}.json')
                restarts.append({'r': r, 'full_train_loss_init': init_loss, 'full_train_loss': train_loss, 'sha256': sha256_file(path),
                                 'elapsed_seconds': time.monotonic() - started, 'loss_last100_mean': float(np.mean([h[0] for h in hist[-100:]]))})
                mlflow.log_metrics({'full_train_loss': train_loss}, step=r)
            pick = select_restart([x['full_train_loss'] for x in restarts])
            best = Path(t)/'checkpoint.npz'; best.write_bytes((Path(t)/f'restart{pick}.npz').read_bytes())
            sha = sha256_file(best); mlflow.log_artifact(str(best), 'results')
        res = {'checkpoint_sha256': sha, 'selected_restart': pick, 'restarts': restarts, 'peak_working_set_bytes': int(peak_working_set())}
        config.update(result=res, run_complete=True); log_contract(mlflow, contract, config); mlflow.log_dict(res, 'results.json')
        for fpath in (Path(__file__), ROOT/'word_energy/ising_selector_b.py'):
            mlflow.log_artifact(str(fpath), 'source_snapshot')
        print(json.dumps({'run': run.info.run_id, 'arm': arm, 'seed': seed, 'pick': pick, 'train_losses': [x['full_train_loss'] for x in restarts]}), flush=True)


def component_stats(p, centers):
    """TV between the two cue distributions p(c|w,+1), p(c|w,-1) and the dominant prior, per center."""
    _, jnp, _ = _imports(); f = IBm.make_functions(); P = {k: jnp.asarray(v) for k, v in p.items()}; c = jnp.asarray(np.asarray(centers))
    sc = np.asarray(f['scores'](P, c)); lp = sc - sc.max(-1, keepdims=True); pr = np.exp(lp); pr /= pr.sum(-1, keepdims=True)
    tv = .5*np.abs(pr[:, 0] - pr[:, 1]).sum(-1); rho = np.exp(np.asarray(f['log_prior'](P, c))).max(-1)
    return tv, rho


def r311(data_run, do_train=True):
    if do_train:
        for seed in SEEDS:
            for arm in ARMS11:
                if subprocess.call([sys.executable, str(Path(__file__)), 'train11', arm, str(seed), data_run], cwd=ROOT):
                    raise SystemExit(f'training failed {arm} {seed}')
    mlflow.set_tracking_uri(tracking_uri()); client = MlflowClient(); exp = client.get_experiment_by_name(EXPERIMENT)
    data, cfg, stage, n_c, n_q = load(client, data_run)
    if stage != 'r3':
        raise ValueError('r3 needs the synthetic data run')
    ec, eu, es, ed = data['eval_center'], data['eval_cues'], data['eval_sense'], data['eval_doc']; group = data['group']
    lo = np.log(data['true_dist']); lpv = np.log(np.maximum(data['true_prev'], 1e-300))
    ol = lpv[ec] + np.stack([np.where(eu >= 0, lo[ec, s][np.arange(len(ec))[:, None], np.maximum(eu, 0)], 0).sum(1) for s in range(2)], 1)
    oracle = np.exp(ol - ol.max(1, keepdims=True)); oracle /= oracle.sum(1, keepdims=True)
    rng = np.random.default_rng(PAIR_SEED); pairs = {}
    for w in range(n_c):                                                       # identical pair draw to Pindaan 10 R3
        if group[w] == 0:
            continue
        idx = np.flatnonzero(ec == w); o = es[idx]; pairs[w] = (idx, sample_pairs(o, ed[idx], rng), sample_typed(o, ed[idx], rng))

    def aucs(P, w):
        idx, (same, diff), (aa, bb, ab) = pairs[w]; Q = P[idx]; dd = tv_sim(Q, ab)
        return {'bal': auc(tv_sim(Q, same), tv_sim(Q, diff)), 'aa': auc(tv_sim(Q, aa), dd), 'bb': auc(tv_sim(Q, bb), dd)}
    o_auc = {w: aucs(oracle, w) for w in pairs}; g50 = [w for w in pairs if group[w] == 1]; two = list(pairs)
    single = np.flatnonzero(group == 0); models = {}; per_seed = {}; restart_desc = {}
    for seed in SEEDS:
        for arm in ARMS11 + ('IB2', 'IB1', 'B1m', 'B2'):
            name = f'sense-b-r3-B2-seed{seed}' if arm == 'B2' else f'ising-b-r3-{arm}-seed{seed}'
            rid, p = latest_checkpoint(client, exp, name, data_run)
            f = Bm.make_functions() if arm == 'B2' else (model('B1m', seed, n_c, n_q)[0] if arm == 'B1m' else IBm.make_functions())
            post, ce, off = evaluate(f, p, ec, eu)
            rec = {'run_id': rid, 'auc': {int(w): aucs(post, w) for w in pairs}, 'ce_by_target': [float(ce[ec == w].mean()) for w in range(n_c)],
                   'usage_dominant_by_target': [float(max(post[ec == w].mean(0))) for w in range(n_c)]}
            if 'kappa' in p:
                tv, rho = component_stats(p, np.arange(n_c)); rec['component_tv_by_target'] = tv.tolist(); rec['prior_dominant_by_target'] = rho.tolist()
                rec['kappa_norm_by_target'] = np.linalg.norm(p['kappa'], axis=1).tolist(); ss = []
                for w in single:
                    Q = post[ec == w]; i = rng.integers(len(Q), size=400); j = rng.integers(len(Q), size=400); ss.append(float((.5*np.abs(Q[i] - Q[j]).sum(1)).mean()))
                rec['single_sense_mean_pair_tv'] = float(np.mean(ss))
            models[f'{arm}:{seed}'] = rec
        ib1 = models[f'IB1:{seed}']; m_or = float(np.mean([o_auc[w]['bal'] for w in g50])); per_seed[seed] = {'oracle_auc_bal_50': m_or}
        for arm in ARMS11:
            m = models[f'{arm}:{seed}']; m_a = float(np.mean([m['auc'][w]['bal'] for w in g50]))
            ce_d = float(np.mean([ib1['ce_by_target'][w] - m['ce_by_target'][w] for w in two]))
            per_seed[seed][arm] = {'auc_bal_50': m_a, 'gate_i': m_a - .5 >= .5*(m_or - .5), 'ce_IB1_minus_arm_two_sense': ce_d, 'gate_ii': ce_d > 0,
                                   'ce_arm_minus_B2_two_sense': float(np.mean([m['ce_by_target'][w] - models[f'B2:{seed}']['ce_by_target'][w] for w in two])),
                                   'ce_B1m_minus_arm_two_sense': float(np.mean([models[f'B1m:{seed}']['ce_by_target'][w] - m['ce_by_target'][w] for w in two])),
                                   'component_tv_50': float(np.mean([m['component_tv_by_target'][w] for w in g50])),
                                   'prior_dominant_50': float(np.mean([m['prior_dominant_by_target'][w] for w in g50]))}
        per_seed[seed]['IB1_all_half'] = all(abs(v - .5) < 1e-12 for w in pairs for v in ib1['auc'][w].values())
        # descriptive only: EVAL AUC of every IB2wsk restart (selection already fixed by TRAIN loss)
        rid = models[f'IB2wsk:{seed}']['run_id']; res = json.loads(Path(client.download_artifacts(rid, 'results.json')).read_text()); rows = []
        for x in res['restarts']:
            cp = Path(client.download_artifacts(rid, f"results/restart{x['r']}.npz"))
            if sha256_file(cp) != x['sha256']:
                raise ValueError('restart checkpoint hash mismatch')
            with np.load(cp) as z:
                post = evaluate(IBm.make_functions(), {k: z[k] for k in z.files}, ec, eu)[0]
            rows.append({'r': x['r'], 'full_train_loss': x['full_train_loss'], 'auc_bal_50': float(np.mean([aucs(post, w)['bal'] for w in g50]))})
        restart_desc[str(seed)] = {'selected': res['selected_restart'], 'restarts': rows}
    groups = {'50:50': g50, '90:10': [w for w in pairs if group[w] == 2]}
    table = {f'{g}:{ty}': {'oracle': float(np.mean([o_auc[w][ty] for w in ws])),
                           **{arm: [float(np.mean([models[f'{arm}:{s}']['auc'][w][ty] for w in ws])) for s in SEEDS] for arm in ARMS11 + ('IB2', 'B2')}}
             for g, ws in groups.items() for ty in ('bal', 'aa', 'bb')}
    iii = all(v['IB1_all_half'] for v in per_seed.values()); gate = {'iii': iii}
    for arm in ARMS11:
        gi = int(sum(per_seed[s][arm]['gate_i'] for s in SEEDS)); gii = int(sum(per_seed[s][arm]['gate_ii'] for s in SEEDS))
        gate[arm] = {'i_seeds': gi, 'ii_seeds': gii, 'R3_pass': gi >= 2 and gii >= 2 and iii}
    verdict = ('ib_ws_recovers_senses' if gate['IB2ws']['R3_pass'] else 'ib_wsk_recovers_senses' if gate['IB2wsk']['R3_pass'] else 'ib_opt_not_sufficient')
    result = {'data_run': data_run, 'gate': gate, 'verdict': verdict, 'per_seed': {str(k): v for k, v in per_seed.items()}, 'auc_table': table,
              'wsk_restarts_descriptive': restart_desc, 'models': models,
              'decision': 'stop; R4 needs user decision' if verdict != 'ib_opt_not_sufficient' else 'critic checkpoint; R4 not run'}
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name='ising-b-r3-pindaan11-gate') as run:
        mlflow.set_tags({'stage': 'pindaan11-r3', 'semcor_read': 'false', 'training': 'none', 'verdict': verdict})
        log_contract(mlflow, RunContract('classical', 'cpu_gpu_simulator', 'Pindaan 11 R3 gate (IB warm-start arms on synthetic known senses)',
                     'held-out-cue CE; 1 - TV selector posterior similarity', 'selector h in {-1,+1}; leaf spins {-1,+1}^6', 'beta=1 absorbed',
                     'exact enumeration', PAIR_SEED, data_run, 'synthetic 600/300 per center', 'star selector + leaf blocks', 'classical reference only'), {'gate': gate})
        mlflow.log_dict(result, 'results.json'); mlflow.log_artifact(str(Path(__file__)), 'source_snapshot')
        print('RUN', run.info.run_id); print(json.dumps({'gate': gate, 'verdict': verdict, 'per_seed': result['per_seed'], 'auc_table': table,
                                                         'wsk_restarts': restart_desc}, indent=1))


if __name__ == '__main__':
    if sys.argv[1] == 'train':
        train(sys.argv[2], int(sys.argv[3]), sys.argv[4])
    elif sys.argv[1] == 'r3':
        r3(sys.argv[2], do_train=sys.argv[3:] != ['eval-only'])
    elif sys.argv[1] == 'train11':
        train11(sys.argv[2], int(sys.argv[3]), sys.argv[4])
    elif sys.argv[1] == 'r311':
        r311(sys.argv[2], do_train=sys.argv[3:] != ['eval-only'])
