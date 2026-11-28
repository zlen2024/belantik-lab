"""Pindaan 14 (frozen in 35b7cba): label-free rotation of the B2 teacher split, then IB2-distill (tests H_add vs H_copy+b on R3).

Usage:
  run_ising_b_rotation.py point SEED THETA DATA_RUN   rotated teacher, distill, IB2d0 student (one MLflow run)
  run_ising_b_rotation.py curve DATA_RUN [eval-only]   all points, evaluation and the frozen decision
Rotated teacher: per center m = (t0+t1)/2, D = (t0-t1)/2, u = D/|D|, r = random unit vector orthogonal to u (default_rng(777 + seed));
t_wz = m +/- |D| (cos th u + sin th r); e, b, pi unchanged.  THETA in {45, 55, 65, 75} degrees.
Student: Pindaan 12 distill (3 restarts) then IB2d0 (kappa = Pindaan 10 .01 draw, pi = 0), frozen 6000-update recipe.
Decision over partial points (A_T in [.60, .80]): < 3 -> teacher_range_insufficient; mean(A_S - A_T) >= .03 and mean(A_S - max(A_T, A_0)) >= .03
-> ib_adds_beyond_teacher; mean(A_S - A_T) <= -.03 -> ib_below_teacher; else ib_tracks_teacher.  A_0 = Pindaan 10 IB2 (from scratch).
"""
from pathlib import Path
import json, subprocess, sys, tempfile, time
import mlflow, numpy as np
from mlflow.tracking import MlflowClient
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts.run_ising_corrected_joint import peak_working_set
from scripts.run_ising_b import EXPERIMENT, PAIR_SEED, evaluate, latest_checkpoint, load, optimise
from scripts.run_ising_b_distill import distilled_params, fit_distill, teacher_targets
from scripts.run_ising_b_teacher_curve import contract
from scripts.validate_pseudoword_auc import auc, sample_pairs, tv_sim
from scripts.validate_pseudoword_v3b import sample_typed
from word_energy.ising.exact_training import _imports
from word_energy.sense_gate_training import BATCH, CLIP, LR, SEEDS
from scripts.run_sense_b import UPDATES   # 6000, the value optimise() uses (sense_gate_training.UPDATES is 600; erratum)
from word_energy import ising_selector_b as IBm, sense_mixture_b as Bm
from word_energy.tracking import log_contract, sha256_file, tracking_uri

THETAS = (45, 55, 65, 75); LO, HI = .60, .80; MARGIN = .03; MIN_POINTS = 3


def rotate_teacher(b2, theta_deg, seed):
    """Label-free rotation of each center's component split by theta in the 21-d field space."""
    t = np.asarray(b2['t'], dtype=np.float64); m = t.mean(1); D = (t[:, 0] - t[:, 1])/2; nrm = np.linalg.norm(D, axis=1, keepdims=True)
    u = D/nrm; r = np.random.default_rng(777 + seed).normal(size=D.shape); r -= (r*u).sum(1, keepdims=True)*u; r /= np.linalg.norm(r, axis=1, keepdims=True)
    a = np.deg2rad(theta_deg); dd = nrm*(np.cos(a)*u + np.sin(a)*r)
    out = {k: np.asarray(v) for k, v in b2.items()}; out['t'] = np.stack([m + dd, m - dd], 1); return out


def decide(points):
    """points: list of (A_T, A_S, A_0). Frozen Pindaan 14 rule over partial-teacher points."""
    mid = [(t, s, z) for t, s, z in points if LO <= t <= HI]
    if len(mid) < MIN_POINTS:
        return 'teacher_range_insufficient', mid
    dt = np.mean([s - t for t, s, z in mid]); db = np.mean([s - max(t, z) for t, s, z in mid])
    if dt >= MARGIN and db >= MARGIN:
        return 'ib_adds_beyond_teacher', mid
    if dt <= -MARGIN:
        return 'ib_below_teacher', mid
    return 'ib_tracks_teacher', mid


def point(seed, theta, data_run):
    if seed not in SEEDS or theta not in THETAS:
        raise ValueError('seed or theta outside the frozen set')
    jax, jnp, optax = _imports()
    if jax.default_backend() != 'cpu':
        raise ValueError('CPU required')
    started = time.monotonic(); client = MlflowClient(tracking_uri()); data, cfg, stage, n_c, n_q = load(client, data_run)
    if stage != 'r3':
        raise ValueError('Pindaan 14 covers R3 only')
    exp = client.get_experiment_by_name(EXPERIMENT); b2_run, b2 = latest_checkpoint(client, exp, f'sense-b-r3-B2-seed{seed}', data_run)
    teacher = rotate_teacher(b2, theta, seed); lt, w = teacher_targets(teacher); fit, objs, pick = fit_distill(lt, w, seed)
    center, cues = data['train_center'], data['train_cues']; f = IBm.make_functions()
    p0 = distilled_params(fit, teacher, seed, n_c, n_q, 'IB2d0'); p, hist = optimise(f, p0, center, cues, seed, time.monotonic())
    config = {'seed': seed, 'theta_deg': theta, 'base_teacher_run': b2_run, 'data_run': data_run, 'distill': {'objectives': objs, 'selected': pick},
              'student_arm': 'IB2d0', 'student_updates': UPDATES, 'batch': BATCH, 'lr': LR, 'clip': CLIP, 'semcor_read': False,
              'versions': {'jax': jax.__version__, 'optax': optax.__version__, 'numpy': np.__version__}}
    mlflow.set_tracking_uri(tracking_uri()); mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=f'ising-b-r3-rot{theta}-seed{seed}') as run:
        mlflow.set_tags({'stage': 'pindaan14-r3', 'seed': str(seed), 'theta_deg': str(theta), 'data_run': data_run, 'semcor_read': 'false',
                         'trained_with_classical_teacher': 'true'})
        c = contract(f'Pindaan 14 point: B2 teacher rotated {theta} deg, IB2d0 student', seed, data_run); log_contract(mlflow, c, config)
        with tempfile.TemporaryDirectory() as t:
            shas = {}
            for name, q in (('teacher.npz', teacher), ('init.npz', p0), ('checkpoint.npz', p)):
                path = Path(t)/name; np.savez_compressed(path, **{k: np.asarray(x) for k, x in q.items()}); mlflow.log_artifact(str(path), 'results'); shas[name] = sha256_file(path)
        res = {'sha256': shas, 'loss_last100_mean': float(np.mean([h[0] for h in hist[-100:]])), 'elapsed_seconds': time.monotonic() - started,
               'peak_working_set_bytes': int(peak_working_set())}
        config.update(result=res, run_complete=True); log_contract(mlflow, c, config); mlflow.log_dict(res, 'results.json')
        for fpath in (Path(__file__), ROOT/'scripts/run_ising_b_distill.py', ROOT/'scripts/run_ising_b.py'):
            mlflow.log_artifact(str(fpath), 'source_snapshot')
        print(json.dumps({'run': run.info.run_id, 'seed': seed, 'theta': theta, 'distill': objs, 'seconds': res['elapsed_seconds']}), flush=True)


def load_point(client, exp, seed, theta, data_run):
    run = client.search_runs([exp.experiment_id], f"tags.mlflow.runName = 'ising-b-r3-rot{theta}-seed{seed}' and attributes.status = 'FINISHED'",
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


def curve(data_run, do_train=True):
    if do_train:
        for seed in SEEDS:
            for theta in THETAS:
                if subprocess.call([sys.executable, str(Path(__file__)), 'point', str(seed), str(theta), data_run], cwd=ROOT):
                    raise SystemExit(f'point failed {seed} {theta}')
    mlflow.set_tracking_uri(tracking_uri()); client = MlflowClient(); exp = client.get_experiment_by_name(EXPERIMENT)
    data, cfg, stage, n_c, n_q = load(client, data_run)
    ec, eu, es, ed = data['eval_center'], data['eval_cues'], data['eval_sense'], data['eval_doc']; group = data['group']
    rng = np.random.default_rng(PAIR_SEED); pairs = {}
    for w in range(n_c):                                                       # identical pair draw to Pindaan 10 R3
        if group[w] == 0:
            continue
        idx = np.flatnonzero(ec == w); o = es[idx]; pairs[w] = (idx, sample_pairs(o, ed[idx], rng), sample_typed(o, ed[idx], rng))
    g50 = [w for w in pairs if group[w] == 1]; two_mask = np.isin(ec, list(pairs)); fB, fI = Bm.make_functions(), IBm.make_functions()

    def per_center(P):
        out = []
        for w in g50:
            idx, (same, diff_), _ = pairs[w]; Q = P[idx]; out.append(auc(tv_sim(Q, same), tv_sim(Q, diff_)))
        return np.array(out)

    def comp_tv(b2):
        lt, _ = teacher_targets(b2); pr = np.exp(lt); return float((.5*np.abs(pr[:, 0] - pr[:, 1]).sum(-1))[g50].mean())
    rows = []
    for seed in SEEDS:
        _, ib2 = latest_checkpoint(client, exp, f'ising-b-r3-IB2-seed{seed}', data_run); a0 = float(per_center(evaluate(fI, ib2, ec, eu)[0]).mean())
        for theta in THETAS:
            rid, teacher, student = load_point(client, exp, seed, theta, data_run)
            pt, ct, _ = evaluate(fB, teacher, ec, eu); ps, cs, offs = evaluate(fI, student, ec, eu); at, as_ = per_center(pt), per_center(ps)
            st, ss = at > .8, as_ > .8
            rows.append({'seed': seed, 'theta': theta, 'run': rid, 'A_T': float(at.mean()), 'A_S': float(as_.mean()), 'A_0': a0,
                         'solved_teacher': int(st.sum()), 'solved_student': int(ss.sum()), 'solved_both': int((st & ss).sum()), 'solved_student_only': int((ss & ~st).sum()),
                         'teacher_component_tv_50': comp_tv(teacher), 'ce_student_minus_teacher_two_sense': float((cs - ct)[two_mask].mean()),
                         'student_cooccurrence_gain_two_sense': float((offs - cs)[two_mask].mean())})
    verdict, mid = decide([(r['A_T'], r['A_S'], r['A_0']) for r in rows])
    x = np.array([r['A_T'] for r in rows]) - .5; y = np.array([r['A_S'] for r in rows]) - .5
    summary = {'verdict': verdict, 'n_partial': len(mid), 'mean_S_minus_T_partial': float(np.mean([s - t for t, s, z in mid])) if mid else None,
               'mean_S_minus_max_T_0_partial': float(np.mean([s - max(t, z) for t, s, z in mid])) if mid else None, 'ols_slope_all': float(np.polyfit(x, y, 1)[0])}
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name='ising-b-r3-pindaan14-rotation') as run:
        mlflow.set_tags({'stage': 'pindaan14-r3', 'semcor_read': 'false', 'training': 'none', 'verdict': verdict})
        log_contract(mlflow, contract('Pindaan 14 teacher-rotation test (decision run)', PAIR_SEED, data_run), {'summary': summary})
        mlflow.log_dict({'summary': summary, 'points': rows}, 'results.json'); mlflow.log_artifact(str(Path(__file__)), 'source_snapshot')
        print('RUN', run.info.run_id); print(json.dumps({'summary': summary, 'points': rows}, indent=1))


if __name__ == '__main__':
    if sys.argv[1] == 'point':
        point(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
    elif sys.argv[1] == 'curve':
        curve(sys.argv[2], do_train=sys.argv[3:] != ['eval-only'])
