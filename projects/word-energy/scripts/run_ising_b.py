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


if __name__ == '__main__':
    if sys.argv[1] == 'train':
        train(sys.argv[2], int(sys.argv[3]), sys.argv[4])
    elif sys.argv[1] == 'r3':
        r3(sys.argv[2], do_train=sys.argv[3:] != ['eval-only'])
