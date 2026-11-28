"""Pindaan 13 (frozen in 64596d7): teacher-dependence curve for IB2-distill (tests H_copy on R3 synthetic data).

Usage:
  run_ising_b_teacher_curve.py point SEED U DATA_RUN   weakened teacher B2_U, distill, IB2d0 student (one MLflow run)
  run_ising_b_teacher_curve.py curve DATA_RUN [eval-only]   preflight, all points, evaluation and the frozen decision
Teacher B2_U = Pindaan 9 B2 (K=2, d=21) trained for U updates on the prefix batches(n, seed, U); U in {100,200,400,800,1600};
U = 6000 reuses the Pindaan 12 teacher (sense-b-r3-B2-seed*) and student (ising-b-r3-IB2d0-seed*).
Student: Pindaan 12 distill fit to B2_U, then arm IB2d0 (kappa = Pindaan 10 .01 draw, pi = 0), frozen 6000-update recipe.
Decision over weak-teacher points (A_T < .75):  < 3 points -> teacher_range_insufficient;  mean D >= .03 and D > 0 in >= 2/3 -> ib_adds_beyond_teacher;
mean D <= -.03 -> ib_below_teacher;  else ib_tracks_teacher.   D = A_S - A_T (macro AUC_bal 50:50 on EVAL, Pindaan 10 pairs).
"""
from pathlib import Path
import json, subprocess, sys, tempfile, time
import mlflow, numpy as np
from mlflow.tracking import MlflowClient
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts.run_ising_corrected_joint import peak_working_set
from scripts.run_ising_b import EXPERIMENT, PAIR_SEED, evaluate, latest_checkpoint, load, optimise
from scripts.run_ising_b_distill import distilled_params, fit_distill, teacher_targets
from scripts.validate_pseudoword_auc import auc, sample_pairs, tv_sim
from scripts.validate_pseudoword_v3b import sample_typed
from word_energy.ising.exact_training import _imports
from word_energy.sense_gate_training import BATCH, CLIP, LR, SEEDS, batches
from word_energy import ising_selector_b as IBm, sense_mixture_b as Bm
from word_energy.tracking import RunContract, log_contract, sha256_file, tracking_uri

LEVELS = (100, 200, 400, 800, 1600); FULL = 6000; WEAK = .75; MARGIN = .03; PREFLIGHT_TOL = 1e-8


def train_teacher(seed, U, center, cues, n_c, n_q):
    """Pindaan 9 B2 recipe for U updates (prefix of the 6000-update batch stream)."""
    jax, jnp, optax = _imports(); f = Bm.make_functions(); p = Bm.init_params(seed, n_c, n_q, 2, 21); order = batches(len(center), seed, U)
    opt = optax.chain(optax.clip_by_global_norm(CLIP), optax.adam(LR)); st = opt.init(p)

    @jax.jit
    def step(p, st, c, u):
        value, gr = jax.value_and_grad(f['loss'])(p, c, u); upd, st = opt.update(gr, st, p)
        return optax.apply_updates(p, upd), st, value
    for u in range(U):
        p, st, value = step(p, st, jnp.asarray(center[order[u]]), jnp.asarray(cues[order[u]]))
        if not np.isfinite(float(value)):
            raise FloatingPointError('non-finite teacher loss')
    return {k: np.asarray(x) for k, x in p.items()}


def decide(points):
    """points: list of (A_T, A_S). Frozen Pindaan 13 rule over weak-teacher points."""
    weak = [(t, s) for t, s in points if t < WEAK]
    if len(weak) < 3:
        return 'teacher_range_insufficient', weak
    d = np.array([s - t for t, s in weak])
    if d.mean() >= MARGIN and (d > 0).mean() >= 2/3:
        return 'ib_adds_beyond_teacher', weak
    if d.mean() <= -MARGIN:
        return 'ib_below_teacher', weak
    return 'ib_tracks_teacher', weak


def contract(desc, seed, data_run):
    return RunContract('classical', 'cpu_gpu_simulator', desc,
                       'teacher: B mixture softmax(e_c.t_wz+b_c); student IB: score=b_c+logsumexp_u[logq_c(u)+(a+h kappa).u]; loss = LOO held-out-cue CE',
                       'teacher categorical components; student selector h in {-1,+1}, leaf spins {-1,+1}^6', 'beta=1 absorbed',
                       'exact enumeration; Adam .01 clip 5; distill fit Adam cosine .03', seed, data_run,
                       'R3 synthetic TRAIN windows only; holdout and SemCor untouched', 'star selector + leaf blocks (student)', 'classical reference; teacher-dependence curve')


def point(seed, U, data_run):
    if seed not in SEEDS or U not in LEVELS:
        raise ValueError('seed or level outside the frozen set')
    jax, jnp, optax = _imports()
    if jax.default_backend() != 'cpu':
        raise ValueError('CPU required')
    started = time.monotonic(); client = MlflowClient(tracking_uri()); data, cfg, stage, n_c, n_q = load(client, data_run)
    if stage != 'r3':
        raise ValueError('Pindaan 13 covers R3 only')
    center, cues = data['train_center'], data['train_cues']
    teacher = train_teacher(seed, U, center, cues, n_c, n_q); t_teacher = time.monotonic() - started
    lt, w = teacher_targets(teacher); fit, objs, pick = fit_distill(lt, w, seed)
    f = IBm.make_functions(); p0 = distilled_params(fit, teacher, seed, n_c, n_q, 'IB2d0'); p, hist = optimise(f, p0, center, cues, seed, time.monotonic())
    config = {'seed': seed, 'teacher_updates': U, 'data_run': data_run, 'teacher_seconds': t_teacher, 'distill': {'objectives': objs, 'selected': pick},
              'student_arm': 'IB2d0', 'student_updates': FULL, 'batch': BATCH, 'lr': LR, 'clip': CLIP, 'semcor_read': False,
              'versions': {'jax': jax.__version__, 'optax': optax.__version__, 'numpy': np.__version__}}
    mlflow.set_tracking_uri(tracking_uri()); mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=f'ising-b-r3-tcurve-U{U}-seed{seed}') as run:
        mlflow.set_tags({'stage': 'pindaan13-r3', 'seed': str(seed), 'teacher_updates': str(U), 'data_run': data_run, 'semcor_read': 'false'})
        c = contract(f'Pindaan 13 point: B2 teacher U={U}, IB2d0 student', seed, data_run); log_contract(mlflow, c, config)
        with tempfile.TemporaryDirectory() as t:
            shas = {}
            for name, q in (('teacher.npz', teacher), ('init.npz', p0), ('checkpoint.npz', p)):
                path = Path(t)/name; np.savez_compressed(path, **{k: np.asarray(x) for k, x in q.items()}); mlflow.log_artifact(str(path), 'results'); shas[name] = sha256_file(path)
        res = {'sha256': shas, 'loss_last100_mean': float(np.mean([h[0] for h in hist[-100:]])), 'elapsed_seconds': time.monotonic() - started,
               'peak_working_set_bytes': int(peak_working_set())}
        config.update(result=res, run_complete=True); log_contract(mlflow, c, config); mlflow.log_dict(res, 'results.json')
        for fpath in (Path(__file__), ROOT/'scripts/run_ising_b_distill.py', ROOT/'scripts/run_ising_b.py'):
            mlflow.log_artifact(str(fpath), 'source_snapshot')
        print(json.dumps({'run': run.info.run_id, 'seed': seed, 'U': U, 'distill': objs, 'seconds': res['elapsed_seconds']}), flush=True)


def load_point(client, exp, seed, U, data_run):
    run = client.search_runs([exp.experiment_id], f"tags.mlflow.runName = 'ising-b-r3-tcurve-U{U}-seed{seed}' and attributes.status = 'FINISHED'",
                             order_by=['start_time DESC'])[0]
    if run.data.tags.get('data_run') != data_run:
        raise ValueError('point not trained on this data run')
    res = json.loads(Path(client.download_artifacts(run.info.run_id, 'results.json')).read_text()); out = {}
    for name in ('teacher.npz', 'checkpoint.npz'):
        cp = Path(client.download_artifacts(run.info.run_id, f'results/{name}'))
        if sha256_file(cp) != res['sha256'][name]:
            raise ValueError('checkpoint hash mismatch')
        with np.load(cp) as z:
            out[name] = {k: z[k] for k in z.files}
    return run.info.run_id, out['teacher.npz'], out['checkpoint.npz']


def preflight(client, exp, data_run):
    data, _, _, n_c, n_q = load(client, data_run); _, ref = latest_checkpoint(client, exp, 'sense-b-r3-B2-seed17', data_run)
    p = train_teacher(17, FULL, data['train_center'], data['train_cues'], n_c, n_q); diff = max(float(np.abs(p[k] - ref[k]).max()) for k in ref)
    if diff > PREFLIGHT_TOL:
        raise SystemExit(f'preflight failed: teacher replay differs from Pindaan 9 B2 seed 17 by {diff}')
    return diff


def curve(data_run, do_train=True):
    mlflow.set_tracking_uri(tracking_uri()); client = MlflowClient(); exp = client.get_experiment_by_name(EXPERIMENT)
    diff = preflight(client, exp, data_run); print(json.dumps({'preflight_max_abs_diff': diff}), flush=True)
    if do_train:
        for seed in SEEDS:
            for U in LEVELS:
                if subprocess.call([sys.executable, str(Path(__file__)), 'point', str(seed), str(U), data_run], cwd=ROOT):
                    raise SystemExit(f'point failed {seed} {U}')
    data, cfg, stage, n_c, n_q = load(client, data_run)
    ec, eu, es, ed = data['eval_center'], data['eval_cues'], data['eval_sense'], data['eval_doc']; group = data['group']
    rng = np.random.default_rng(PAIR_SEED); pairs = {}
    for w in range(n_c):                                                       # identical pair draw to Pindaan 10 R3
        if group[w] == 0:
            continue
        idx = np.flatnonzero(ec == w); o = es[idx]; pairs[w] = (idx, sample_pairs(o, ed[idx], rng), sample_typed(o, ed[idx], rng))
    g50 = [w for w in pairs if group[w] == 1]; two_mask = np.isin(ec, list(pairs)); fB, fI = Bm.make_functions(), IBm.make_functions()

    def bal50(P):
        out = []
        for w in g50:
            idx, (same, diff_), _ = pairs[w]; Q = P[idx]; out.append(auc(tv_sim(Q, same), tv_sim(Q, diff_)))
        return float(np.mean(out))

    def comp_tv(b2):
        lt, _ = teacher_targets(b2); pr = np.exp(lt); return float((.5*np.abs(pr[:, 0] - pr[:, 1]).sum(-1))[g50].mean())
    rows = []
    for seed in SEEDS:
        for U in LEVELS + (FULL,):
            if U == FULL:
                tid, teacher = latest_checkpoint(client, exp, f'sense-b-r3-B2-seed{seed}', data_run)
                sid, student = latest_checkpoint(client, exp, f'ising-b-r3-IB2d0-seed{seed}', data_run)
            else:
                sid, teacher, student = load_point(client, exp, seed, U, data_run); tid = sid
            pt, ct, _ = evaluate(fB, teacher, ec, eu); ps, cs, offs = evaluate(fI, student, ec, eu)
            rows.append({'seed': seed, 'U': U, 'teacher_run': tid, 'student_run': sid, 'A_T': bal50(pt), 'A_S': bal50(ps),
                         'teacher_component_tv_50': comp_tv(teacher), 'ce_student_minus_teacher_two_sense': float((cs - ct)[two_mask].mean()),
                         'student_cooccurrence_gain_two_sense': float((offs - cs)[two_mask].mean())})
            rows[-1]['D'] = rows[-1]['A_S'] - rows[-1]['A_T']
    verdict, weak = decide([(r['A_T'], r['A_S']) for r in rows])
    x = np.array([r['A_T'] for r in rows]) - .5; y = np.array([r['A_S'] for r in rows]) - .5; slope = float(np.polyfit(x, y, 1)[0])
    dw = [s - t for t, s in weak]
    summary = {'verdict': verdict, 'n_weak': len(weak), 'mean_D_weak': float(np.mean(dw)) if dw else None,
               'frac_D_pos_weak': float(np.mean(np.array(dw) > 0)) if dw else None, 'ols_slope_all': slope, 'preflight_max_abs_diff': diff}
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name='ising-b-r3-pindaan13-curve') as run:
        mlflow.set_tags({'stage': 'pindaan13-r3', 'semcor_read': 'false', 'training': 'none', 'verdict': verdict})
        log_contract(mlflow, contract('Pindaan 13 teacher-dependence curve (decision run)', PAIR_SEED, data_run), {'summary': summary})
        mlflow.log_dict({'summary': summary, 'points': rows}, 'results.json'); mlflow.log_artifact(str(Path(__file__)), 'source_snapshot')
        print('RUN', run.info.run_id); print(json.dumps({'summary': summary, 'points': [{k: r[k] for k in ('seed', 'U', 'A_T', 'A_S', 'D')} for r in rows]}, indent=1))


if __name__ == '__main__':
    if sys.argv[1] == 'point':
        point(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
    elif sys.argv[1] == 'curve':
        curve(sys.argv[2], do_train=sys.argv[3:] != ['eval-only'])
