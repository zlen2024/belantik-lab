"""Pindaan 16: H_shared synthetic test (spec frozen in SENSE_MECHANISM_GATE_PROTOCOL.md Pindaan 16, commit 5446b50).

Commands (project root, .venv python):
  train-local G COND ARM SEED      train one model locally and log it (device_class cpu_gpu_simulator)
  train-all-local                  all 60 trainings locally
  decide                           evaluate all logged trainings and log the frozen decision run `ising-b-p16-decision`
Modal execution lives in scripts/modal_p16.py and logs through `log_training` here.
"""
from pathlib import Path
import hashlib, json, sys, tempfile
import mlflow, numpy as np
from mlflow.tracking import MlflowClient
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import build_sense_b_synthetic as S
from scripts.run_sense_b import EXPERIMENT, PAIR_SEED, UPDATES as RUN_SENSE_B_UPDATES
from scripts.audit_text8_canonical_evaluator import artifact_dir
from scripts.run_ising_b import evaluate
from scripts.validate_pseudoword_auc import auc, sample_pairs, tv_sim
from scripts.validate_pseudoword_v3b import sample_typed
from word_energy.shared_topics_training import UPDATES, model, train_core
from word_energy.sense_gate_training import SEEDS
from word_energy.text8_development import sha_array
from word_energy.tracking import RunContract, log_contract, sha256_file, tracking_uri

GENS = (20261201, 20261202, 20261203, 20261204, 20261205); CONDS = ('independent', 'shared'); ARMS = ('IB2', 'B2')
N_EXTRA = 40; N_C = S.N_CENTERS + N_EXTRA; N_Q = S.N_CUES; STAGE = 'pindaan16'
assert UPDATES == RUN_SENSE_B_UPDATES


# ---------------------------------------------------------------- generator (§16.1)

def generate16(g, cond):
    """Frozen R3 generator for centers 0-29 (identical in both conditions) + 40 one-sense centers 30-69.

    Extra centers use their own stream SeedSequence([g, 16, 1]). All 40 independent topics are always drawn first, so
    the stream is consumed identically in both conditions; under `shared`, center 30+j uses the cue distribution of
    sense j%2 of center 10+j//2 instead.
    """
    if cond not in CONDS:
        raise ValueError(cond)
    base = S.generate(g); rng = np.random.default_rng(np.random.SeedSequence([g, 16, 1]))
    rank = np.random.default_rng(g).permutation(S.N_CUES) + 1; bg = (1.0/rank)/(1.0/rank).sum()
    extra = np.zeros((N_EXTRA, S.N_CUES))
    for j in range(N_EXTRA):
        topic = rng.choice(S.N_CUES, S.TOPIC, replace=False); d = .2*bg.copy(); d[topic] += .8/S.TOPIC; extra[j] = d
    if cond == 'shared':
        extra = np.stack([base['true_dist'][10 + j//2, j % 2] for j in range(N_EXTRA)])
    data = {}
    for split, n in (('train', S.N_TRAIN), ('eval', S.N_EVAL)):
        C, Q, K = [], [], []
        for j in range(N_EXTRA):
            k = rng.integers(2, 5, size=n)
            for kk in k:
                cs = rng.choice(S.N_CUES, kk, p=extra[j]); C.append(S.N_CENTERS + j); Q.append(list(cs) + [-1]*(4 - kk)); K.append(kk)
        m = len(C); off = int(base[f'{split}_doc'].max()) + 1
        data[f'{split}_center'] = np.concatenate([base[f'{split}_center'], np.array(C, np.int64)])
        data[f'{split}_cues'] = np.concatenate([base[f'{split}_cues'], np.array(Q, np.int64)])
        data[f'{split}_k'] = np.concatenate([base[f'{split}_k'], np.array(K, np.int64)])
        data[f'{split}_sense'] = np.concatenate([base[f'{split}_sense'], np.zeros(m, np.int64)])
        data[f'{split}_doc'] = np.concatenate([base[f'{split}_doc'], off + np.arange(m, dtype=np.int64)])
    data['group'] = np.concatenate([base['group'], np.full(N_EXTRA, 3, np.int64)])
    data['true_prev'] = np.concatenate([base['true_prev'], np.tile([1., 0.], (N_EXTRA, 1))])
    data['true_dist'] = np.concatenate([base['true_dist'], np.stack([extra, extra], 1)])
    return data


def data_hash(data):
    return hashlib.sha256('|'.join(f'{k}:{sha_array(data[k])}' for k in sorted(data)).encode()).hexdigest()


def run_name(arm, g, cond, seed):
    return f'ising-b-p16-{arm}-g{g}-{cond}-seed{seed}'


# ---------------------------------------------------------------- logging (shared by local and Modal paths)

def log_training(arm, g, cond, seed, res, device_class, backend_note):
    if arm not in ARMS or g not in GENS or cond not in CONDS or seed not in SEEDS:
        raise ValueError('outside the frozen set')
    dh = data_hash(generate16(g, cond)); hist = res['history']
    contract = RunContract('classical', device_class, f'Pindaan 16 H_shared: {arm} from scratch on synthetic {cond} topics',
                           'IB: score(c|w,h)=b_c+logsumexp_u[logq_c(u)+(a_w+h kappa_w).u]; B2: softmax(e_c.t_wz+b_c) mixture; loss = leave-one-out held-out-cue CE',
                           'selector h in {-1,+1}; leaf spins {-1,+1}^6' if arm == 'IB2' else 'classical mixture z in {0,1}', 'beta=1 absorbed',
                           f'exact enumeration; Adam .01 clip 5; {UPDATES} updates batch 128', seed, dh,
                           f'synthetic generator g={g} cond={cond}: TRAIN windows only; EVAL unread in training; holdout, PW-EVAL and SemCor untouched',
                           'star: selector + k leaf blocks of 6 spins' if arm == 'IB2' else 'no graph (classical)',
                           f'classical float64 reference; {backend_note}')
    config = {'arm': arm, 'generator_seed': g, 'condition': cond, 'seed': seed, 'n_centers': N_C, 'n_cues': N_Q, 'updates': UPDATES,
              'data_hash': dh, 'env': res['env'], 'device_class': device_class, 'backend': backend_note, 'semcor_read': False}
    mlflow.set_tracking_uri(tracking_uri()); mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=run_name(arm, g, cond, seed)) as run:
        mlflow.set_tags({'stage': STAGE, 'arm': arm, 'seed': str(seed), 'generator_seed': str(g), 'condition': cond, 'data_hash': dh,
                         'device_class': device_class, 'semcor_read': 'false'})
        with tempfile.TemporaryDirectory() as t:
            path = Path(t)/'checkpoint.npz'; np.savez_compressed(path, **res['params']); sha = sha256_file(path); mlflow.log_artifact(str(path), 'results')
        out = {'checkpoint_sha256': sha, 'loss_first_last': [hist[0][0], hist[-1][0]], 'loss_last100_mean': float(np.mean([h[0] for h in hist[-100:]])),
               'elapsed_seconds': res['seconds'], 'peak_rss_bytes': res['peak_rss_bytes']}
        config.update(result=out, run_complete=True); log_contract(mlflow, contract, config)
        for i in range(49, len(hist), 50):
            mlflow.log_metrics({'train_loss': hist[i][0], 'grad_norm': hist[i][1]}, step=i + 1)
        mlflow.log_dict(out, 'results.json'); mlflow.log_dict({'history': hist}, 'history.json')
        for fpath in (Path(__file__), ROOT/'word_energy/shared_topics_training.py', ROOT/'word_energy/ising_selector_b.py', ROOT/'word_energy/sense_mixture_b.py'):
            mlflow.log_artifact(str(fpath), 'source_snapshot')
        print(json.dumps({'run': run.info.run_id, 'name': run_name(arm, g, cond, seed), 'loss': out['loss_first_last'], 'seconds': res['seconds']}), flush=True)
        return run.info.run_id


def train_local(g, cond, arm, seed):
    data = generate16(g, cond)
    res = train_core(arm, seed, data['train_center'], data['train_cues'], N_C, N_Q)
    return log_training(arm, g, cond, seed, res, 'cpu_gpu_simulator', 'local CPU')


def jobs():
    return [(g, c, a, s) for g in GENS for c in CONDS for a in ARMS for s in SEEDS]


# ---------------------------------------------------------------- evaluation and decision (§16.3-16.4)

def load_checkpoint(client, exp, arm, g, cond, seed, dh):
    runs = client.search_runs([exp.experiment_id], f"tags.mlflow.runName = '{run_name(arm, g, cond, seed)}' and attributes.status = 'FINISHED' "
                              f"and tags.stage = '{STAGE}'", order_by=['start_time DESC'])
    if not runs:
        raise ValueError(f'missing {run_name(arm, g, cond, seed)}')
    run = runs[0]
    if run.data.tags.get('data_hash') != dh:
        raise ValueError('data hash mismatch')
    root = artifact_dir(client, run.info.run_id); res = json.loads((root/'results.json').read_text()); cp = root/'results/checkpoint.npz'
    if sha256_file(cp) != res['checkpoint_sha256']:
        raise ValueError('checkpoint hash mismatch')
    with np.load(cp) as z:
        return run, res, {k: z[k] for k in z.files}


def oracle_posterior(data):
    ec, eu = data['eval_center'], data['eval_cues']; lo = np.log(np.maximum(data['true_dist'], 1e-300)); lpv = np.log(np.maximum(data['true_prev'], 1e-300))
    ol = lpv[ec] + np.stack([np.where(eu >= 0, lo[ec, s][np.arange(len(ec))[:, None], np.maximum(eu, 0)], 0).sum(1) for s in range(2)], 1)
    o = np.exp(ol - ol.max(1, keepdims=True)); return o/o.sum(1, keepdims=True)


def make_pairs(data):
    ec, es, ed, group = data['eval_center'], data['eval_sense'], data['eval_doc'], data['group']; rng = np.random.default_rng(PAIR_SEED); pairs = {}
    for w in range(N_C):
        if group[w] not in (1, 2):
            continue
        idx = np.flatnonzero(ec == w); o = es[idx]; pairs[w] = (idx, sample_pairs(o, ed[idx], rng), sample_typed(o, ed[idx], rng))
    return pairs


def aucs(P, pairs, w):
    idx, (same, diff), (aa, bb, ab) = pairs[w]; Q = P[idx]; dd = tv_sim(Q, ab)
    return {'bal': auc(tv_sim(Q, same), tv_sim(Q, diff)), 'aa': auc(tv_sim(Q, aa), dd), 'bb': auc(tv_sim(Q, bb), dd)}


def spurious_split(P, data, groups):
    rng = np.random.default_rng(PAIR_SEED + 16); ec = data['eval_center']; out = []
    for w in np.flatnonzero(np.isin(data['group'], groups)):
        Q = P[ec == w]; i = rng.integers(len(Q), size=400); j = rng.integers(len(Q), size=400); out.append(float((.5*np.abs(Q[i] - Q[j]).sum(1)).mean()))
    return float(np.mean(out))


def decide_rule(cells):
    """cells[(g, cond)] = {'oracle': float, 'ib': float (seed-mean IB2 AUC_bal 50:50)}. Returns (verdict, details)."""
    gate = {k: v['ib'] - .5 >= .5*(v['oracle'] - .5) for k, v in cells.items()}
    delta = {g: cells[(g, 'shared')]['ib'] - cells[(g, 'independent')]['ib'] for g in GENS}
    d = {'gate_i': {f'{g}:{c}': gate[(g, c)] for g, c in cells}, 'delta': {str(g): v for g, v in delta.items()},
         'mean_delta': float(np.mean(list(delta.values()))), 'n_delta_pos': int(sum(v > 0 for v in delta.values())),
         'shared_pass': int(sum(gate[(g, 'shared')] for g in GENS)), 'independent_pass': int(sum(gate[(g, 'independent')] for g in GENS))}
    if any(v['oracle'] < .90 for v in cells.values()):
        return 'generator_invalid', d
    if d['independent_pass'] >= 3:
        return 'independent_also_passes', d
    if d['shared_pass'] >= 4 and len(GENS) - d['independent_pass'] >= 4 and d['n_delta_pos'] == 5 and d['mean_delta'] >= .10:
        return 'h_shared_supported', d
    if d['n_delta_pos'] >= 4 and d['mean_delta'] >= .05:
        return 'sharing_helps_partially', d
    return 'h_shared_not_supported', d


def decide():
    mlflow.set_tracking_uri(tracking_uri()); client = MlflowClient(); exp = client.get_experiment_by_name(EXPERIMENT)
    cells, per, models, costs = {}, {}, {}, []
    for g in GENS:
        for cond in CONDS:
            data = generate16(g, cond); dh = data_hash(data); ec, eu = data['eval_center'], data['eval_cues']; pairs = make_pairs(data)
            g50 = [w for w in pairs if data['group'][w] == 1]; g90 = [w for w in pairs if data['group'][w] == 2]
            o = {w: aucs(oracle_posterior(data), pairs, w) for w in pairs}
            rec = {'data_hash': dh, 'oracle': {f'{n}:{ty}': float(np.mean([o[w][ty] for w in ws])) for n, ws in (('50:50', g50), ('90:10', g90)) for ty in ('bal', 'aa', 'bb')}}
            for arm in ARMS:
                for seed in SEEDS:
                    run, res, p = load_checkpoint(client, exp, arm, g, cond, seed, dh); f = model(arm, seed, N_C, N_Q)[0]
                    post, ce, _ = evaluate(f, p, ec, eu); a = {w: aucs(post, pairs, w) for w in pairs}
                    m = {f'{n}:{ty}': float(np.mean([a[w][ty] for w in ws])) for n, ws in (('50:50', g50), ('90:10', g90)) for ty in ('bal', 'aa', 'bb')}
                    m.update(run_id=run.info.run_id, ce_two_sense=float(ce[np.isin(ec, g50 + g90)].mean()), ce_all=float(ce.mean()),
                             spurious_one_sense_orig=spurious_split(post, data, [0]), spurious_one_sense_extra=spurious_split(post, data, [3]),
                             device_class=run.data.tags.get('device_class'))
                    rec[f'{arm}:{seed}'] = m; costs.append({'run': run_name(arm, g, cond, seed), 'seconds': res['elapsed_seconds'], 'device_class': m['device_class']})
            per[f'{g}:{cond}'] = rec
            cells[(g, cond)] = {'oracle': rec['oracle']['50:50:bal'], 'ib': float(np.mean([rec[f'IB2:{s}']['50:50:bal'] for s in SEEDS]))}
    verdict, d = decide_rule(cells)
    desc = {f'{arm}_{cell}_{cond}': float(np.mean([per[f'{g}:{cond}'][f'{arm}:{s}'][cell] for g in GENS for s in SEEDS]))
            for arm in ARMS for cond in CONDS for cell in ('50:50:bal', '90:10:bal', '90:10:aa', '90:10:bb')}
    desc['B2_delta_50_bal_by_g'] = {str(g): float(np.mean([per[f'{g}:shared'][f'B2:{s}']['50:50:bal'] - per[f'{g}:independent'][f'B2:{s}']['50:50:bal'] for s in SEEDS])) for g in GENS}
    desc['IB2_delta_by_g_seed'] = {f'{g}:{s}': per[f'{g}:shared'][f'IB2:{s}']['50:50:bal'] - per[f'{g}:independent'][f'IB2:{s}']['50:50:bal'] for g in GENS for s in SEEDS}
    result = {'verdict': verdict, 'decision': d, 'cells': {f'{g}:{c}': v for (g, c), v in cells.items()}, 'descriptive': desc, 'per_cell': per, 'costs': costs}
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name='ising-b-p16-decision') as run:
        mlflow.set_tags({'stage': STAGE, 'semcor_read': 'false', 'training': 'none', 'verdict': verdict})
        log_contract(mlflow, RunContract('classical', 'cpu_gpu_simulator', 'Pindaan 16 H_shared decision (evaluation only)',
                     '1 - TV selector posterior similarity; R3 gate (i)', 'selector h in {-1,+1}', 'beta=1 absorbed', 'exact enumeration', PAIR_SEED,
                     ','.join(v['data_hash'] for v in per.values()), 'synthetic EVAL windows (5 generators x 2 conditions)', 'star selector + leaf blocks',
                     'classical reference only; generator is unit of analysis (5 clusters)'), {'verdict': verdict})
        mlflow.log_dict(result, 'results.json'); mlflow.log_artifact(str(Path(__file__)), 'source_snapshot')
        print('RUN', run.info.run_id); print(json.dumps({'verdict': verdict, 'decision': d, 'cells': result['cells'], 'descriptive': desc}, indent=1))


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'train-local':
        train_local(int(sys.argv[2]), sys.argv[3], sys.argv[4], int(sys.argv[5]))
    elif cmd == 'train-all-local':
        for j in jobs():
            train_local(*j)
    elif cmd == 'decide':
        decide()
    else:
        raise SystemExit(__doc__)
