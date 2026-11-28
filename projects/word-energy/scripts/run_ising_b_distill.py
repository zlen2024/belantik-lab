"""Pindaan 12 (frozen in c7a3e8f): IB2-distill. Ising6 cue codes fitted to the label-free B2 teacher, then the frozen IB recipe.

Usage:
  run_ising_b_distill.py train ARM SEED DATA_RUN   ARM in IB2d / IB2d0
  run_ising_b_distill.py r3 DATA_RUN [eval-only]   train both arms x seeds 17/29/43, apply the R3 gate to each arm
Distill (reads only the B2 checkpoint): minimise (1/N_c) sum_w sum_z rho_B(z|w) KL(p_B(.|w,z) || p_IB(.|t_wz)) over shared Ising6 codes,
b and free fields t_wz; Adam, cosine .03 -> .05 x .03, 6000 full-batch steps, 3 restarts (key 1000 s + r), keep the lowest fit objective.
Map (z = 0 <-> h = +1): a = (t0 + t1)/2, kappa = (t0 - t1)/2.  IB2d: pi = pi_B0 - pi_B1.  IB2d0: kappa = Pindaan 10 .01 draw, pi = 0.
"""
from pathlib import Path
import json, subprocess, sys, tempfile, time
import mlflow, numpy as np
from mlflow.tracking import MlflowClient
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts.run_ising_corrected_joint import peak_working_set
from scripts.run_ising_b import EXPERIMENT, PAIR_SEED, component_stats, evaluate, latest_checkpoint, load, model, optimise
from scripts.validate_pseudoword_auc import auc, sample_pairs, tv_sim
from scripts.validate_pseudoword_v3b import sample_typed
from word_energy.ising.exact_training import _imports
from word_energy.sense_gate_training import BATCH, CLIP, LR, SEEDS
from scripts.run_sense_b import UPDATES   # 6000, the value optimise() uses (sense_gate_training.UPDATES is 600; erratum)
from word_energy import ising_selector_b as IBm, sense_mixture_b as Bm
from word_energy.star_posterior import pair_products, states
from word_energy.tracking import RunContract, log_contract, sha256_file, tracking_uri

ARMS12 = ('IB2d', 'IB2d0'); FIT_STEPS = 6000; FIT_LR = .03; FIT_RESTARTS = 3


def teacher_targets(b2):
    """B2 component emissions log p_B(c|w,z) (N_c, 2, V) and weights rho_B(z|w) (N_c, 2), from parameters only."""
    logits = np.einsum('wzd,vd->wzv', np.asarray(b2['t']), np.asarray(b2['e'])) + np.asarray(b2['b'])[None, None, :]
    lp = logits - logits.max(-1, keepdims=True); lp = lp - np.log(np.exp(lp).sum(-1, keepdims=True))
    pi = np.asarray(b2['pi']); w = np.exp(pi - pi.max(-1, keepdims=True)); w /= w.sum(-1, keepdims=True)
    return lp, w


def ib_emission_logp(p):
    """log p_IB(c | t) for every field row of p['t'] (..., 6) under the frozen Ising6 parametrisation."""
    jax, jnp, _ = _imports(); S = jnp.asarray(states(IBm.D), dtype=jnp.float64); P = jnp.asarray(pair_products(IBm.D), dtype=jnp.float64)
    L = (2.5*jnp.tanh(p['biases']))@S.T + (2*jnp.tanh(p['internal']))@P.T; lq = L - jax.scipy.special.logsumexp(L, axis=1, keepdims=True)
    TS = jnp.einsum('...d,ud->...u', p['t'], S)
    F = jax.scipy.special.logsumexp(lq[None, None, :, :] + TS[:, :, None, :], axis=-1)        # (N_c, 2, V)
    sc = F + p['b'][None, None, :]; return sc - jax.scipy.special.logsumexp(sc, axis=-1, keepdims=True)


def distill_objective(p, lt, w):
    _, jnp, _ = _imports(); kl = (jnp.exp(lt)*(lt - ib_emission_logp(p))).sum(-1)
    return (w*kl).sum(-1).mean()


def fit_distill(lt, w, seed, steps=FIT_STEPS, restarts=FIT_RESTARTS):
    jax, jnp, optax = _imports(); n_c, _, V = lt.shape; LT, W = jnp.asarray(lt), jnp.asarray(w); npair = IBm.D*(IBm.D - 1)//2; out = []
    for r in range(restarts):
        k = jax.random.split(jax.random.key(1000*seed + r), 3)
        p = {'biases': .1*jax.random.normal(k[0], (V, IBm.D), dtype=jnp.float64), 'internal': .1*jax.random.normal(k[1], (V, npair), dtype=jnp.float64),
             'b': jnp.zeros(V, dtype=jnp.float64), 't': jax.random.normal(k[2], (n_c, 2, IBm.D), dtype=jnp.float64)}
        opt = optax.adam(optax.cosine_decay_schedule(FIT_LR, steps, .05)); st = opt.init(p)

        @jax.jit
        def step(p, st):
            v, g = jax.value_and_grad(distill_objective)(p, LT, W); u, st = opt.update(g, st, p); return optax.apply_updates(p, u), st, v
        for _ in range(steps):
            p, st, v = step(p, st)
        out.append((float(distill_objective(p, LT, W)), {k_: np.asarray(x) for k_, x in p.items()}))
    objs = [o for o, _ in out]; pick = int(np.argmin(objs)); return out[pick][1], objs, pick


def distilled_params(fit, b2, seed, n_c, n_q, arm):
    """IB2 parameters from a distill fit (z = 0 <-> h = +1)."""
    _, jnp, _ = _imports(); t = np.asarray(fit['t'])
    p = {'biases': jnp.asarray(fit['biases']), 'internal': jnp.asarray(fit['internal']), 'b': jnp.asarray(fit['b']), 'a': jnp.asarray((t[:, 0] + t[:, 1])/2)}
    if arm == 'IB2d':
        pi = np.asarray(b2['pi']); p['kappa'] = jnp.asarray((t[:, 0] - t[:, 1])/2); p['pi'] = jnp.asarray(pi[:, 0] - pi[:, 1])
    elif arm == 'IB2d0':
        p['kappa'] = jnp.asarray(np.asarray(IBm.init_params(seed, n_c, n_q, 'IB2')['kappa'])); p['pi'] = jnp.zeros(n_c, dtype=jnp.float64)
    else:
        raise ValueError(arm)
    return p


def train(arm, seed, data_run):
    if arm not in ARMS12 or seed not in SEEDS:
        raise ValueError('arm or seed outside the frozen set')
    jax, jnp, optax = _imports()
    if jax.default_backend() != 'cpu':
        raise ValueError('CPU required')
    started = time.monotonic(); client = MlflowClient(tracking_uri()); data, cfg, stage, n_c, n_q = load(client, data_run)
    if stage != 'r3':
        raise ValueError('Pindaan 12 covers R3 only')
    exp = client.get_experiment_by_name(EXPERIMENT); b2_run, b2 = latest_checkpoint(client, exp, f'sense-b-r3-B2-seed{seed}', data_run)
    lt, w = teacher_targets(b2); fit, objs, pick = fit_distill(lt, w, seed); fit_seconds = time.monotonic() - started
    f = IBm.make_functions(); center, cues = data['train_center'], data['train_cues']; p0 = distilled_params(fit, b2, seed, n_c, n_q, arm)
    init_train = float(np.mean(evaluate(f, p0, center, cues)[1]))
    config = {'arm': arm, 'seed': seed, 'data_run': data_run, 'stage': stage, 'teacher_run': b2_run, 'distill': {'steps': FIT_STEPS, 'lr': FIT_LR,
              'restarts': FIT_RESTARTS, 'objectives': objs, 'selected': pick, 'seconds': fit_seconds}, 'updates': UPDATES, 'batch': BATCH, 'lr': LR, 'clip': CLIP,
              'semcor_read': False, 'versions': {'jax': jax.__version__, 'optax': optax.__version__, 'numpy': np.__version__}}
    contract = RunContract('classical', 'cpu_gpu_simulator', f'Ising selector B arm {arm} (Pindaan 12 distilled from label-free B2)',
                           'IB: score(c|w,h)=b_c+logsumexp_u[logq_c(u)+(a_w+h kappa_w).u], E_j=-(a+h kappa).u-L_c(u) (lower = more compatible); loss = leave-one-out held-out-cue CE',
                           'selector h in {-1,+1}; leaf spins {-1,+1}^6', 'beta=1 absorbed', 'exact enumeration of 2 x 64 states per cue; distill fit then Adam .01 clip 5',
                           seed, data_run, f'{stage}: train windows of {data_run}; teacher B2 parameters only; holdout and SemCor untouched',
                           'star: selector + k leaf blocks of 6 spins (internal couplings from cue code)', 'classical exact reference; trained with a classical B2 teacher')
    mlflow.set_tracking_uri(tracking_uri()); mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=f'ising-b-r3-{arm}-seed{seed}') as run:
        mlflow.set_tags({'stage': 'pindaan12-r3', 'arm': arm, 'seed': str(seed), 'data_run': data_run, 'semcor_read': 'false', 'teacher_run': b2_run})
        log_contract(mlflow, contract, config); t0 = time.monotonic()
        p, hist = optimise(f, p0, center, cues, seed, t0)
        train_loss = float(np.mean(evaluate(f, p, center, cues)[1]))
        with tempfile.TemporaryDirectory() as t:
            for name, q in (('init.npz', p0), ('checkpoint.npz', p)):
                path = Path(t)/name; np.savez_compressed(path, **{k: np.asarray(x) for k, x in q.items()}); mlflow.log_artifact(str(path), 'results')
            sha = sha256_file(Path(t)/'checkpoint.npz'); sha0 = sha256_file(Path(t)/'init.npz')
        res = {'checkpoint_sha256': sha, 'init_sha256': sha0, 'full_train_loss_init': init_train, 'full_train_loss': train_loss,
               'loss_last100_mean': float(np.mean([h[0] for h in hist[-100:]])), 'elapsed_seconds': time.monotonic() - started,
               'peak_working_set_bytes': int(peak_working_set())}
        config.update(result=res, run_complete=True); log_contract(mlflow, contract, config)
        mlflow.log_dict(res, 'results.json'); mlflow.log_dict({'history': hist}, 'history.json')
        for fpath in (Path(__file__), ROOT/'scripts/run_ising_b.py', ROOT/'word_energy/ising_selector_b.py'):
            mlflow.log_artifact(str(fpath), 'source_snapshot')
        print(json.dumps({'run': run.info.run_id, 'arm': arm, 'seed': seed, 'distill': objs, 'train_loss': [init_train, train_loss]}), flush=True)


def verdict(gate):
    if gate['IB2d0']['R3_pass']:
        return 'ib_codes_recover_senses'
    return 'ib_needs_teacher_selector' if gate['IB2d']['R3_pass'] else 'ib_distill_fails'


def r3(data_run, do_train=True):
    if do_train:
        for seed in SEEDS:
            for arm in ARMS12:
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
    for w in range(n_c):                                                       # identical pair draw to Pindaan 10 R3
        if group[w] == 0:
            continue
        idx = np.flatnonzero(ec == w); o = es[idx]; pairs[w] = (idx, sample_pairs(o, ed[idx], rng), sample_typed(o, ed[idx], rng))

    def aucs(P, w):
        idx, (same, diff), (aa, bb, ab) = pairs[w]; Q = P[idx]; dd = tv_sim(Q, ab)
        return {'bal': auc(tv_sim(Q, same), tv_sim(Q, diff)), 'aa': auc(tv_sim(Q, aa), dd), 'bb': auc(tv_sim(Q, bb), dd)}
    o_auc = {w: aucs(oracle, w) for w in pairs}; g50 = [w for w in pairs if group[w] == 1]; g90 = [w for w in pairs if group[w] == 2]; two = list(pairs)
    two_mask = np.isin(ec, two); fI = IBm.make_functions(); models = {}; per_seed = {}
    for seed in SEEDS:
        for arm in ARMS12 + ('IB1', 'B1m', 'B2'):
            name = f'sense-b-r3-B2-seed{seed}' if arm == 'B2' else f'ising-b-r3-{arm}-seed{seed}'
            rid, p = latest_checkpoint(client, exp, name, data_run)
            f = Bm.make_functions() if arm == 'B2' else (model('B1m', seed, n_c, n_q)[0] if arm == 'B1m' else fI)
            post, ce, off = evaluate(f, p, ec, eu)
            rec = {'run_id': rid, 'auc': {int(w): aucs(post, w) for w in pairs}, 'ce_by_target': [float(ce[ec == w].mean()) for w in range(n_c)]}
            if arm in ARMS12:
                tv, rho = component_stats(p, np.arange(n_c)); rec['component_tv_50'] = float(tv[g50].mean()); rec['prior_dominant_50'] = float(rho[g50].mean())
                rec['eval_cooccurrence_gain_two_sense'] = float((off - ce)[two_mask].mean())
                cp = Path(client.download_artifacts(rid, 'results/init.npz')); res = json.loads(Path(client.download_artifacts(rid, 'results.json')).read_text())
                if sha256_file(cp) != res['init_sha256']:
                    raise ValueError('init checkpoint hash mismatch')
                with np.load(cp) as z:
                    post0, ce0, off0 = evaluate(fI, {k: z[k] for k in z.files}, ec, eu)
                rec['init'] = {'auc_bal_50': float(np.mean([aucs(post0, w)['bal'] for w in g50])), 'auc_bal_90': float(np.mean([aucs(post0, w)['bal'] for w in g90])),
                               'eval_cooccurrence_gain_two_sense': float((off0 - ce0)[two_mask].mean()), 'full_train_loss': res['full_train_loss_init']}
                rec['full_train_loss'] = res['full_train_loss']
            models[f'{arm}:{seed}'] = rec
        ib1 = models[f'IB1:{seed}']; m_or = float(np.mean([o_auc[w]['bal'] for w in g50])); per_seed[seed] = {'oracle_auc_bal_50': m_or}
        for arm in ARMS12:
            m = models[f'{arm}:{seed}']; m_a = float(np.mean([m['auc'][w]['bal'] for w in g50]))
            ce_d = float(np.mean([ib1['ce_by_target'][w] - m['ce_by_target'][w] for w in two]))
            per_seed[seed][arm] = {'auc_bal_50': m_a, 'gate_i': m_a - .5 >= .5*(m_or - .5), 'ce_IB1_minus_arm_two_sense': ce_d, 'gate_ii': ce_d > 0,
                                   'ce_arm_minus_B2_two_sense': float(np.mean([m['ce_by_target'][w] - models[f'B2:{seed}']['ce_by_target'][w] for w in two])),
                                   'ce_B1m_minus_arm_two_sense': float(np.mean([models[f'B1m:{seed}']['ce_by_target'][w] - m['ce_by_target'][w] for w in two])),
                                   **{k: m[k] for k in ('component_tv_50', 'prior_dominant_50', 'eval_cooccurrence_gain_two_sense', 'full_train_loss', 'init')}}
        per_seed[seed]['IB1_all_half'] = all(abs(v - .5) < 1e-12 for w in pairs for v in ib1['auc'][w].values())
    groups = {'50:50': g50, '90:10': g90}
    table = {f'{g}:{ty}': {'oracle': float(np.mean([o_auc[w][ty] for w in ws])),
                           **{arm: [float(np.mean([models[f'{arm}:{s}']['auc'][w][ty] for w in ws])) for s in SEEDS] for arm in ARMS12 + ('B2',)}}
             for g, ws in groups.items() for ty in ('bal', 'aa', 'bb')}
    iii = all(v['IB1_all_half'] for v in per_seed.values()); gate = {'iii': iii}
    for arm in ARMS12:
        gi = int(sum(per_seed[s][arm]['gate_i'] for s in SEEDS)); gii = int(sum(per_seed[s][arm]['gate_ii'] for s in SEEDS))
        gate[arm] = {'i_seeds': gi, 'ii_seeds': gii, 'R3_pass': gi >= 2 and gii >= 2 and iii}
    v = verdict(gate)
    result = {'data_run': data_run, 'gate': gate, 'verdict': v, 'per_seed': {str(k): x for k, x in per_seed.items()}, 'auc_table': table, 'models': models,
              'decision': 'critic checkpoint; R4 not run' if v == 'ib_distill_fails' else 'stop; R4 needs user decision'}
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name='ising-b-r3-pindaan12-gate') as run:
        mlflow.set_tags({'stage': 'pindaan12-r3', 'semcor_read': 'false', 'training': 'none', 'verdict': v})
        log_contract(mlflow, RunContract('classical', 'cpu_gpu_simulator', 'Pindaan 12 R3 gate (IB2-distill arms on synthetic known senses)',
                     'held-out-cue CE; 1 - TV selector posterior similarity', 'selector h in {-1,+1}; leaf spins {-1,+1}^6', 'beta=1 absorbed',
                     'exact enumeration', PAIR_SEED, data_run, 'synthetic 600/300 per center', 'star selector + leaf blocks', 'classical reference only'), {'gate': gate})
        mlflow.log_dict(result, 'results.json'); mlflow.log_artifact(str(Path(__file__)), 'source_snapshot')
        print('RUN', run.info.run_id); print(json.dumps({'gate': gate, 'verdict': v, 'per_seed': result['per_seed'], 'auc_table': table}, indent=1))


if __name__ == '__main__':
    if sys.argv[1] == 'train':
        train(sys.argv[2], int(sys.argv[3]), sys.argv[4])
    elif sys.argv[1] == 'r3':
        r3(sys.argv[2], do_train=sys.argv[3:] != ['eval-only'])
