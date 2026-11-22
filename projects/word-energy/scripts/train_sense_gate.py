"""Stage 1 trainer: one arm x seed of SENSE_MECHANISM_GATE_PROTOCOL.md §5.2 on planted-polysemy v1.

Usage: python scripts/train_sense_gate.py ARM SEED [v1 | v2 N_POLY]   (ARM in H,A,B,C,D; SEED in 17,29,43)
v1 runs are named stage1-ARM-seedSEED; v2 (Pindaan 3) runs stage1v2-ARM-seedSEED.
Reads the synthetic train split for training (label-free view), train+validation for the
fit-only readout. The synthetic test split is not read.
"""
from pathlib import Path
import hashlib, json, sys, tempfile, time
import mlflow, numpy as np, scipy, sklearn
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts.check_sense_gate_oracle_witness import evaluate
from scripts.run_ising_corrected_joint import peak_working_set
from word_energy.ising.exact_training import _imports
from word_energy.planted_polysemy import make_corpus, make_corpus_v2, pair_view, training_view, window_cues
from word_energy.sense_gate_readout import macro_sense, ridge_predict
from word_energy.sense_gate_training import (ARMS, BATCH, CLIP, LR, N_NEG, PRIOR_SCALE, SEEDS, UPDATES, as_pair_windows,
                                             batches, center_prior, init_params, make_functions, negatives)
from word_energy.star_posterior import StarPosterior, cue_mean_spins, unary_logits
from word_energy.tracking import RunContract, log_contract, sha256_file, tracking_uri

EXPERIMENT = 'word-energy-sense-mechanism-gate'
EPS = 1e-3


def tree_hash(p, keys):
    h = hashlib.sha256()
    for k in keys:
        h.update(k.encode()); h.update(np.ascontiguousarray(np.asarray(p[k])).tobytes())
    return h.hexdigest()


def training_arrays(corpus, data):
    if data == 'pairs':
        return as_pair_windows(pair_view(corpus))
    v = training_view(corpus)
    return v['center'].astype(np.int64), v['cues'].astype(np.int64), v['k'].astype(np.int64)


def preflight(jax, jnp, fns, p, alt_p, loss, batch, corpus, normalise):
    """§5.2 rungs: finite difference vs autodiff, init identity across caps, posterior parity."""
    center, cues, k, neg = batch
    value, grad = jax.value_and_grad(loss)(p, center, cues, k, neg)
    rng = np.random.default_rng(0)
    v = {key: jnp.asarray(rng.normal(size=np.shape(x))) for key, x in p.items()}
    eps = 1e-5
    plus = {key: p[key] + eps*v[key] for key in p}; minus = {key: p[key] - eps*v[key] for key in p}
    fd = (float(loss(plus, center, cues, k, neg)) - float(loss(minus, center, cues, k, neg)))/(2*eps)
    ad = float(sum(jnp.vdot(grad[key], v[key]) for key in p))
    np.testing.assert_allclose(ad, fd, rtol=1e-5, atol=1e-9)
    alt_fns = fns['alt']
    np.testing.assert_allclose(np.asarray(fns['center_scores'](p, cues, k)), np.asarray(alt_fns['center_scores'](alt_p, cues, k)), rtol=0, atol=1e-12)
    keys = ('biases', 'internal', 'interaction')
    assert tree_hash(p, keys) == tree_hash(alt_p, keys)
    # Posterior parity with the frozen numpy evaluator on train windows (windows convention).
    tr = corpus['splits']['train']; idx = np.arange(16)
    logits = unary_logits(np.asarray(p['biases']), np.asarray(p['internal'])); g = np.asarray(fns['coupling'](p))
    ref = StarPosterior(logits, g, f'preflight-{tree_hash(p, keys)[:12]}').batch(tr['center'][idx], [window_cues(tr, i) for i in idx])
    ours = np.asarray(fns['window_posterior'](p, jnp.asarray(tr['center'][idx]), jnp.asarray(tr['cues'][idx]), jnp.asarray(tr['k'][idx])))
    np.testing.assert_allclose(ours, ref, rtol=0, atol=1e-10)
    return {'initial_loss': float(value), 'finite_difference': fd, 'autodiff': ad, 'init_param_hash': tree_hash(p, keys),
            'posterior_parity_max_abs': float(np.abs(ours-ref).max())}


def cue_mean_readout(q, corpus):
    tr, va = corpus['splits']['train'], corpus['splits']['validation']; poly = corpus['polysemous']
    f = {int(t): cue_mean_spins(q, [window_cues(tr, i) for i in np.flatnonzero(tr['center'] == t)], 6) for t in poly}
    e = {int(t): cue_mean_spins(q, [window_cues(va, i) for i in np.flatnonzero(va['center'] == t)], 6) for t in poly}
    yf = {int(t): tr['sense'][tr['center'] == t] for t in poly}; ye = {int(t): va['sense'][va['center'] == t] for t in poly}
    return macro_sense(poly, f, yf, e, ye, lambda a, y, b: ridge_predict(a, y, b, True))[0]


def main(arm, seed, generator='v1', n_poly=None):
    if arm not in ARMS or seed not in SEEDS or generator not in ('v1', 'v2'):
        raise ValueError('arm, seed or generator outside the frozen set')
    prefix = 'stage1' if generator == 'v1' else 'stage1v2'
    data, objective, lam_max = ARMS[arm]; normalise = data == 'windows'
    jax, jnp, optax = _imports()
    if jax.default_backend() != 'cpu':
        raise ValueError('CPU required')
    started = time.monotonic(); corpus = make_corpus() if generator == 'v1' else make_corpus_v2(n_poly); V = corpus['config']['vocab_size']; C = corpus['n_centers']
    center, cues, k = training_arrays(corpus, data)
    prior = center_prior(center, C)
    order = batches(len(center), seed); neg = negatives(center[order], C, seed)
    fns = make_functions(lam_max, C, prior, normalise)
    fns['alt'] = make_functions(6.0 if lam_max == 1.5 else 1.5, C, prior, normalise)
    fns['window_posterior'] = make_functions(lam_max, C, prior, True)['center_posterior']
    loss = fns[objective]
    p = init_params(seed, V, lam_max); alt_p = init_params(seed, V, 6.0 if lam_max == 1.5 else 1.5)
    first = tuple(jnp.asarray(x) for x in (center[order[0]], cues[order[0]], k[order[0]], neg[0]))
    checks = preflight(jax, jnp, fns, p, alt_p, loss, first, corpus, normalise)
    optimizer = optax.chain(optax.clip_by_global_norm(CLIP), optax.adam(LR)); state = optimizer.init(p)

    @jax.jit
    def step(p, st, c, u, kk, ng):
        value, g = jax.value_and_grad(loss)(p, c, u, kk, ng)
        norm = optax.global_norm(g); upd, st = optimizer.update(g, st, p)
        p = optax.apply_updates(p, upd)
        return p, st, value, norm, fns['coupling'](p)

    config = {'arm': arm, 'seed': seed, 'data': data, 'objective': objective, 'lambda_max': lam_max, 'normalise_by_k': normalise,
              'updates': UPDATES, 'batch': BATCH, 'lr': LR, 'clip': CLIP, 'n_negatives': N_NEG, 'prior_scale': PRIOR_SCALE,
              'unary_scales': [2.5, 2.0], 'initial_lambda': .8, 'generator': corpus['config'], 'generator_hashes': corpus['hashes'],
              'training_rows': int(len(center)), 'preflight': checks, 'test_split_read': False,
              'versions': {'jax': jax.__version__, 'optax': optax.__version__, 'numpy': np.__version__, 'scipy': scipy.__version__, 'sklearn': sklearn.__version__}}
    contract = RunContract('classical', 'cpu_gpu_simulator', f'Ising6 star, arm {arm} ({data}, {objective}, lambda_max {lam_max})',
                           'score(w|ctx)=prior_w+log sum_s q_w(s) prod_c m_c(s); q_w ~ exp(L_w); higher score = lower energy',
                           'spins {-1,+1}', 'beta=1 absorbed', 'exact enumeration of 64 states, no sampler; chain_count/burn_in/sample_count not applicable; Adam .01 clip 5',
                           seed, corpus['hashes']['train.cues'], f"{corpus['config']['version']} train for fitting; validation for gates; test unread",
                           'star: 1 center + k leaves (k=1 pairs for H, 2-4 windows otherwise), 6 spins/node; center spin degree 5+k',
                           'synthetic only; development gates on validation; CPU classical; no THRML or hardware')
    mlflow.set_tracking_uri(tracking_uri()); mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=f'{prefix}-{arm}-seed{seed}') as run:
        mlflow.set_tags({'stage': prefix, 'arm': arm, 'seed': str(seed), 'generator': corpus['config']['version'], 'test_split_read': 'false'})
        log_contract(mlflow, contract, config)
        history = []
        for u in range(UPDATES):
            ix = order[u]
            p, state, value, norm, g = step(p, state, jnp.asarray(center[ix]), jnp.asarray(cues[ix]), jnp.asarray(k[ix]), jnp.asarray(neg[u]))
            lam = float(jnp.sum(g)); row = (float(value), float(norm), lam)
            if not np.isfinite(row).all():
                raise FloatingPointError('non-finite training value')
            if not 0 < lam < lam_max:
                raise ValueError('lambda outside its bound')
            history.append(row)
            if (u+1) % 20 == 0:
                mlflow.log_metrics({'train_loss': row[0], 'grad_norm': row[1], 'lambda': lam}, step=u+1)
                if peak_working_set() > 2*1024**3 or time.monotonic()-started > 900:
                    raise RuntimeError('compute budget exceeded')
        logits = unary_logits(np.asarray(p['biases']), np.asarray(p['internal'])); g = np.asarray(fns['coupling'](p))
        with tempfile.TemporaryDirectory() as t:
            path = Path(t)/'checkpoint.npz'; np.savez_compressed(path, **{key: np.asarray(x) for key, x in p.items()})
            checkpoint_sha = sha256_file(path); mlflow.log_artifact(str(path), 'results')
        tag = f'{arm}-{seed}-{checkpoint_sha[:16]}'
        native = evaluate(StarPosterior(logits, g, tag), corpus, 'native')
        eps = evaluate(StarPosterior(logits, EPS*g, tag), corpus, 'lambda_eps')
        zero = evaluate(StarPosterior(logits, 0*g, tag), corpus, 'g_zero')
        model = StarPosterior(logits, g, tag)
        result = {'checkpoint_sha256': checkpoint_sha, 'final_lambda': float(g.sum()), 'final_g': g.tolist(),
                  'native': native, 'lambda_eps_descriptive': eps, 'g_zero': zero, 'cue_mean_spin_ridge': cue_mean_readout(model.q, corpus),
                  'gate': {'G1': native['G1_poly'] >= .5, 'G2': native['G2']['pass'], 'sense': native['sense_ridge_standardized'] >= .8},
                  'loss_first_last': [history[0][0], history[-1][0]], 'lambda_trajectory': [h[2] for h in history[19::20]],
                  'elapsed_seconds': time.monotonic()-started, 'peak_working_set_bytes': int(peak_working_set())}
        result['arm_seed_pass'] = bool(all(result['gate'].values()))
        assert zero['G2']['S_poly'] < 1e-12 and zero['G1_poly'] == 0
        config.update({'result': result, 'run_complete': True}); log_contract(mlflow, contract, config)
        mlflow.log_dict(result, 'results.json'); mlflow.log_dict({'history': history}, 'history.json')
        mlflow.log_metrics({'G1_poly': native['G1_poly'], 'S_poly': native['G2']['S_poly'], 'S_mono': native['G2']['S_mono'],
                            'sense': native['sense_ridge_standardized'], 'final_lambda': result['final_lambda'], 'arm_seed_pass': float(result['arm_seed_pass'])})
        for f in (Path(__file__), ROOT/'word_energy/sense_gate_training.py', ROOT/'word_energy/star_posterior.py', ROOT/'word_energy/planted_polysemy.py',
                  ROOT/'word_energy/sense_gate_readout.py', ROOT/'scripts/check_sense_gate_oracle_witness.py', ROOT/'notes/SENSE_MECHANISM_GATE_PROTOCOL.md'):
            mlflow.log_artifact(str(f), 'source_snapshot')
        print(json.dumps({'run': run.info.run_id, 'arm': arm, 'seed': seed, 'pass': result['arm_seed_pass'], 'G1': native['G1_poly'],
                          'S_poly': native['G2']['S_poly'], 'S_mono': native['G2']['S_mono'], 'sense': native['sense_ridge_standardized'],
                          'lambda': result['final_lambda'], 'loss': result['loss_first_last'], 'seconds': result['elapsed_seconds']}), flush=True)


if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]), *(sys.argv[3:4] or ['v1']), *([int(sys.argv[4])] if len(sys.argv) > 4 else []))
