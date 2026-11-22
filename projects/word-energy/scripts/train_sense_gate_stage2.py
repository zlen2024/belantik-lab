"""Stage 2 trainer (Pindaan 6): natural WikiText fit windows, 2,000-word vocabulary.

Usage: python scripts/train_sense_gate_stage2.py ARM SEED DATA_RUN
  ARM C  : Ising6 star, O0 (5 uniform negatives), λ_max 6.0, initial λ 5.5   (Stage 1 test P setting)
  ARM D  : Ising6 star, O1 (exact softmax over all 2,000 centers), λ_max 6.0, initial λ 5.5
  ARM V0 : matched vector, 21 dims/word (= Ising unary parameters/word), O0
  ARM V1 : matched vector, O1
Everything else as Pindaan 2: 6000 updates, batch 128, Adam .01, clip 5, prior 0.25 log(count+1).
Label-free gates G1-G3 (Ising arms) on the disjoint GATE windows. No SemCor data is read here.
"""
from pathlib import Path
import hashlib, json, sys, tempfile, time
import mlflow, numpy as np, scipy, sklearn
from mlflow.tracking import MlflowClient
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts.audit_text8_canonical_evaluator import artifact_dir
from scripts.run_ising_corrected_joint import peak_working_set
from word_energy.ising.exact_training import _imports
from word_energy.sense_gate_training import BATCH, CLIP, LR, N_NEG, PRIOR_SCALE, SEEDS, batches, init_params, make_functions, negatives
from word_energy.star_posterior import StarPosterior, UntiedStarPosterior, between_window_tv, displaceable, unary_logits
from word_energy.tracking import RunContract, log_contract, sha256_file, tracking_uri

EXPERIMENT = 'word-energy-sense-mechanism-gate'
ARMS2 = {'C': ('ising', 'O0'), 'D': ('ising', 'O1'), 'V0': ('vector', 'O0'), 'V1': ('vector', 'O1'),
         'Du': ('ising_untied', 'O1'), 'V1u': ('vector_untied', 'O1'),    # Pindaan 7
         'Duf': ('ising_untied', 'O1'), 'V1uf': ('vector_untied', 'O1')}  # Pindaan 8: as Du / V1u with full prior
PRIOR_BY_ARM = {'Duf': 1.0, 'V1uf': 1.0}   # Pindaan 8 (alpha = 1); every other arm keeps PRIOR_SCALE = .25
DATA_FAMILIES = {'sense_gate_windows': 'stage2', 'pseudoword_train_windows': 'pw3b'}   # run-name prefix per data family
UPDATES2, LAM_MAX, LAM0, VEC_DIM = 6000, 6.0, 5.5, 21
GATE_EVERY = 1000; MIN_GATE_WINDOWS = 20; N_PAIRS = 200; GATE_SEED = 20261123


def load_windows(client, data_run):
    run = client.get_run(data_run)
    if run.info.status != 'FINISHED' or run.data.tags.get('model_family') not in DATA_FAMILIES:
        raise ValueError('not a finished stage-2 / pseudoword window data run')
    root = artifact_dir(client, data_run); cfg = json.loads((root/'config.json').read_text())
    with np.load(root/'dataset/windows.npz', allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    from word_energy.text8_development import sha_array
    if any(sha_array(v) != cfg['hashes'][k] for k, v in data.items()):
        raise ValueError('window data hash mismatch')
    cfg['run_prefix'] = DATA_FAMILIES[run.data.tags['model_family']]
    return data, cfg


def vector_functions(n_centers, prior, untied=False):
    jax, jnp, _ = _imports(); prior = jnp.asarray(prior)

    def center_scores(p, cues, k):
        e = p['ctx_emb'] if untied else p['emb']
        ctx = jnp.sum(e[jnp.maximum(cues, 0)]*(cues >= 0)[..., None], axis=1)/k[:, None]
        return prior[None, :] + 6.0*jax.nn.sigmoid(p['scale'])*ctx@p['emb'][:n_centers].T

    def o0(p, center, cues, k, neg):
        sc = center_scores(p, cues, k); b = jnp.arange(sc.shape[0])
        return jnp.mean(jax.nn.softplus(1 - sc[b, center][:, None] + sc[b[:, None], neg]))

    def o1(p, center, cues, k, neg):
        sc = center_scores(p, cues, k); b = jnp.arange(sc.shape[0])
        return jnp.mean(jax.scipy.special.logsumexp(sc, axis=1) - sc[b, center])
    return {'center_scores': center_scores, 'O0': o0, 'O1': o1}


def vector_init(seed, vocab_size):
    jax, jnp, _ = _imports(); key = jax.random.split(jax.random.key(seed), 3)[1]
    return {'emb': .1*jax.random.normal(key, (vocab_size, VEC_DIM), dtype=jnp.float64), 'scale': jnp.asarray(np.log(1/5), dtype=jnp.float64)}


def make_posterior(p, g, tag, uniform_center=False):
    """Exact posterior for tied arms (C, D) or the untied arm Du (Pindaan 7)."""
    logits = unary_logits(np.asarray(p['biases']), np.asarray(p['internal']))
    if not uniform_center and 'cue_biases' not in p:
        return StarPosterior(logits, g, tag)
    cue = unary_logits(np.asarray(p['cue_biases']), np.asarray(p['cue_internal'])) if 'cue_biases' in p else logits
    return UntiedStarPosterior(np.zeros_like(logits) if uniform_center else logits, cue, g, tag)


def ising_gates(p, fns, data, stop_ids, rng_seed=GATE_SEED, counterfactual=False):
    """G1 over non-stop vocabulary (center code); G2 median between-window TV over targets with >= 20 gate windows;
    G3 g=0 kernel. counterfactual=True adds S with a uniform center code (Pindaan 7, descriptive)."""
    logits = unary_logits(np.asarray(p['biases']), np.asarray(p['internal'])); g = np.asarray(fns['coupling'](p))
    keep = np.setdiff1d(np.arange(len(logits)), stop_ids)
    tag = hashlib.sha256(logits.tobytes() + (np.asarray(p['cue_biases']).tobytes() if 'cue_biases' in p else b'')).hexdigest()[:16]
    out = {'lambda': float(g.sum()), 'G1': float(np.mean(displaceable(logits[keep], g)))}
    center, cues = data['gate_center'], data['gate_cues']
    targets = [t for t in np.unique(center) if t not in set(stop_ids) and np.sum(center == t) >= MIN_GATE_WINDOWS]
    conds = [('native', g, False), ('zero', 0*g, False)] + ([('uniform_center', g, True)] if counterfactual else [])
    for name, gg, uni in conds:
        model = make_posterior(p, gg, f'{tag}-{name}', uni); rng = np.random.default_rng(rng_seed); per = []
        for t in targets:
            idx = np.flatnonzero(center == t)
            posts = model.batch([t]*len(idx), [[c for c in row if c >= 0] for row in cues[idx]])
            per.append(between_window_tv(posts, rng, N_PAIRS))
        out[f'S_{name}'] = float(np.median(per)); out[f'S_{name}_p90'] = float(np.quantile(per, .9))
    out['n_targets'] = len(targets)
    out['G1_pass'] = out['G1'] >= .5; out['G2_pass'] = out['S_native'] >= .10; out['G3_pass'] = out['S_zero'] < 1e-12
    return out


def main(arm, seed, data_run):
    if arm not in ARMS2 or seed not in SEEDS:
        raise ValueError('arm or seed outside the frozen set')
    family, objective = ARMS2[arm]
    jax, jnp, optax = _imports()
    if jax.default_backend() != 'cpu':
        raise ValueError('CPU required')
    started = time.monotonic(); client = MlflowClient(tracking_uri()); data, dcfg = load_windows(client, data_run)
    alpha = PRIOR_BY_ARM.get(arm, PRIOR_SCALE); prefix = dcfg['run_prefix']
    V = len(data['pool_center_counts']); prior = alpha*np.log(data['pool_center_counts'] + 1.0)
    stop_ids = np.arange(30)   # (unused source-config read removed in Pindaan 8)
    center, cues, k = data['train_center'], data['train_cues'], data['train_k']
    order = batches(len(center), seed, UPDATES2); neg = negatives(center[order], V, seed)
    untied = family.endswith('_untied'); family = family.replace('_untied', '')
    if family == 'ising':
        fns = make_functions(LAM_MAX, V, prior, True, untied); p = init_params(seed, V, LAM_MAX, LAM0)
        if untied:
            p['cue_biases'] = jnp.array(p['biases']); p['cue_internal'] = jnp.array(p['internal'])
    else:
        fns = vector_functions(V, prior, untied); p = vector_init(seed, V)
        if untied:
            p['ctx_emb'] = jnp.array(p['emb'])
    loss = fns[objective]
    # Preflight: directional finite difference vs autodiff; posterior parity with StarPosterior (Ising).
    first = tuple(jnp.asarray(x) for x in (center[order[0]], cues[order[0]], k[order[0]], neg[0]))
    value, grad = jax.value_and_grad(loss)(p, *first); rng = np.random.default_rng(0)
    v = {key: jnp.asarray(rng.normal(size=np.shape(x))) for key, x in p.items()}; eps = 1e-5
    fd = (float(loss({q: p[q]+eps*v[q] for q in p}, *first)) - float(loss({q: p[q]-eps*v[q] for q in p}, *first)))/(2*eps)
    ad = float(sum(jnp.vdot(grad[q], v[q]) for q in p)); np.testing.assert_allclose(ad, fd, rtol=1e-5, atol=1e-9)
    checks = {'initial_loss': float(value), 'finite_difference': fd, 'autodiff': ad}
    if family == 'ising':
        idx = np.arange(16); g0 = np.asarray(fns['coupling'](p))
        ref = make_posterior(p, g0, f'stage2-pre-{arm}-{seed}').batch(
            center[idx], [[c for c in row if c >= 0] for row in cues[idx]])
        ours = np.asarray(fns['center_posterior'](p, jnp.asarray(center[idx]), jnp.asarray(cues[idx]), jnp.asarray(k[idx])))
        np.testing.assert_allclose(ours, ref, rtol=0, atol=1e-10); checks['posterior_parity_max_abs'] = float(np.abs(ours-ref).max())
        checks['initial_lambda'] = float(g0.sum())
    optimizer = optax.chain(optax.clip_by_global_norm(CLIP), optax.adam(LR)); state = optimizer.init(p)

    @jax.jit
    def step(p, st, c, u, kk, ng):
        value, g = jax.value_and_grad(loss)(p, c, u, kk, ng); norm = optax.global_norm(g)
        upd, st = optimizer.update(g, st, p); return optax.apply_updates(p, upd), st, value, norm

    config = {'arm': arm, 'family': family, 'objective': objective, 'seed': seed, 'data_run': data_run, 'data_hashes': dcfg['hashes'],
              'vocabulary_sha256': dcfg['vocabulary_sha256'], 'updates': UPDATES2, 'batch': BATCH, 'lr': LR, 'clip': CLIP, 'n_negatives': N_NEG,
              'prior': 'alpha*log(pool_count+1)', 'prior_alpha': alpha, 'run_prefix': prefix, 'lambda_max': LAM_MAX if family == 'ising' else None, 'initial_lambda': LAM0 if family == 'ising' else None,
              'vector_dim': VEC_DIM if family == 'vector' else None, 'untied_center_cue': untied, 'preflight': checks, 'semcor_read': False,
              'versions': {'jax': jax.__version__, 'optax': optax.__version__, 'numpy': np.__version__, 'scipy': scipy.__version__, 'sklearn': sklearn.__version__}}
    contract = RunContract('classical', 'cpu_gpu_simulator', f'stage2 {family} arm {arm} ({objective})',
                           'score(w|ctx)=prior_w+log sum_s q_w(s) prod_c m_c(s) (Ising) or prior_w+s e_w.mean(e_c) (vector); higher score = lower energy',
                           'spins {-1,+1} (Ising) / real vectors', 'beta=1 absorbed', 'exact enumeration of 64 states, no sampler; chain_count/burn_in/sample_count not applicable; Adam .01 clip 5',
                           seed, dcfg['hashes']['train_cues'], f'{prefix} fit windows {data_run}: train {len(center)}, gate {len(data["gate_center"])} disjoint; holdout and SemCor untouched',
                           'star: 1 center + k in {2,3,4} leaves, 6 spins/node, center degree 5+k (Ising)', 'natural-text development; WikiText paragraphs; CPU classical; no THRML or hardware')
    mlflow.set_tracking_uri(tracking_uri()); mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=f'{prefix}-{arm}-seed{seed}') as run:
        mlflow.set_tags({'stage': prefix, 'arm': arm, 'seed': str(seed), 'semcor_read': 'false', 'prior_alpha': str(alpha), 'data_run': data_run}); log_contract(mlflow, contract, config)
        history, gates = [], []
        if untied and family == 'ising':
            gates.append({'update': 0, **ising_gates(p, fns, data, stop_ids)}); mlflow.log_dict(gates, 'gate_trajectory.json')
        for u in range(UPDATES2):
            ix = order[u]
            p, state, value, norm = step(p, state, jnp.asarray(center[ix]), jnp.asarray(cues[ix]), jnp.asarray(k[ix]), jnp.asarray(neg[u]))
            row = (float(value), float(norm))
            if not np.isfinite(row).all():
                raise FloatingPointError('non-finite training value')
            history.append(row)
            if (u+1) % 50 == 0:
                mlflow.log_metrics({'train_loss': row[0], 'grad_norm': row[1]}, step=u+1)
                if peak_working_set() > 2*1024**3 or time.monotonic()-started > 1800:
                    raise RuntimeError('compute budget exceeded')
            if family == 'ising' and (u+1) % GATE_EVERY == 0:
                gates.append({'update': u+1, **ising_gates(p, fns, data, stop_ids)}); mlflow.log_dict(gates, 'gate_trajectory.json')
        with tempfile.TemporaryDirectory() as t:
            path = Path(t)/'checkpoint.npz'; np.savez_compressed(path, **{q: np.asarray(x) for q, x in p.items()})
            checkpoint_sha = sha256_file(path); mlflow.log_artifact(str(path), 'results')
        result = {'checkpoint_sha256': checkpoint_sha, 'loss_first_last': [history[0][0], history[-1][0]],
                  'loss_last100_mean': float(np.mean([h[0] for h in history[-100:]])), 'elapsed_seconds': time.monotonic()-started,
                  'peak_working_set_bytes': int(peak_working_set())}
        if family == 'ising':
            final = gates[-1]; result['gates'] = final; result['gate_trajectory'] = gates
            if untied:
                final['S_uniform_center'] = ising_gates(p, fns, data, stop_ids, counterfactual=True)['S_uniform_center']
                result['S_init'] = gates[0]['S_native']; result['S_above_init'] = bool(final['S_native'] > gates[0]['S_native'])
            result['gate_pass'] = bool(final['G1_pass'] and final['G2_pass'] and final['G3_pass'])
            mlflow.log_metrics({'G1': final['G1'], 'S_native': final['S_native'], 'final_lambda': final['lambda'], 'gate_pass': float(result['gate_pass'])})
        config.update({'result': result, 'run_complete': True}); log_contract(mlflow, contract, config)
        mlflow.log_dict(result, 'results.json'); mlflow.log_dict({'history': history}, 'history.json')
        for f in (Path(__file__), ROOT/'word_energy/sense_gate_training.py', ROOT/'word_energy/star_posterior.py', ROOT/'notes/SENSE_MECHANISM_GATE_PROTOCOL.md'):
            mlflow.log_artifact(str(f), 'source_snapshot')
        print(json.dumps({'run': run.info.run_id, 'arm': arm, 'seed': seed, 'loss': result['loss_first_last'],
                          **({k: final[k] for k in ('lambda', 'G1', 'S_native', 'S_zero', 'n_targets')} if family == 'ising' else {}),
                          'gate_pass': result.get('gate_pass'), 'seconds': result['elapsed_seconds']}), flush=True)


if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3])
