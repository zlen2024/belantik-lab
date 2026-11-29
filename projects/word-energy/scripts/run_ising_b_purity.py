"""Pindaan 17: anchor purity test (spec frozen in SENSE_MECHANISM_GATE_PROTOCOL.md Pindaan 17, commit 3ddfef2).

Commands (project root, .venv python):
  train-local G COND ARM SEED      train one model locally and log it (device_class cpu_gpu_simulator)
  decide                           evaluate all logged trainings and log the frozen decision run `ising-b-p17-decision`
Modal execution lives in scripts/modal_p17.py and logs through `log_training` here.
"""
from pathlib import Path
import hashlib, json, sys, tempfile
import mlflow, numpy as np
from mlflow.tracking import MlflowClient
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import build_sense_b_synthetic as S
from scripts.run_sense_b import EXPERIMENT, PAIR_SEED
from scripts.audit_text8_canonical_evaluator import artifact_dir
from scripts.run_ising_b import evaluate
from scripts.run_ising_b_shared import make_pairs, aucs, oracle_posterior, spurious_split
from scripts.validate_pseudoword_auc import auc, sample_pairs, tv_sim
from word_energy.shared_topics_training import UPDATES, model, train_core
from word_energy.sense_gate_training import SEEDS
from word_energy.text8_development import sha_array
from word_energy.tracking import RunContract, log_contract, sha256_file, tracking_uri

GENS = (20261211, 20261212, 20261213, 20261214, 20261215); CONDS = ('pure', 'p75', 'mixed'); ARMS = ('IB2', 'B2')
PURITY = {'pure': 600, 'p75': 450, 'mixed': 300}          # windows of the major sense per extra center (of 600)
N_WORDS = 10; PER_SENSE = 1200; PER_CENTER = 600; N_EXTRA = 4*N_WORDS
N_C = S.N_CENTERS + N_EXTRA; N_Q = S.N_CUES; STAGE = 'pindaan17'
EQUIV = (20261211, 'mixed', 'IB2', 17)


# ---------------------------------------------------------------- generator (§17.1)

def _window(rng, dist):
    kk = int(rng.integers(2, 5)); cs = rng.choice(S.N_CUES, kk, p=dist)
    return list(cs) + [-1]*(4 - kk), kk


def generate17(g, cond):
    """R3 centers 0-29 unchanged; 2400 extra TRAIN windows per 50:50 word drawn once (stream [g,17,1]) and assigned to
    extra centers 30+4i+r (r<2: major sense 0, r>=2: major sense 1) by consecutive blocks; only train_center differs by cond.
    Extra EVAL windows come from stream [g,17,2] after all TRAIN windows."""
    if cond not in CONDS:
        raise ValueError(cond)
    base = S.generate(g); td = base['true_dist']; m = PURITY[cond]; n = PER_CENTER - m
    rng = np.random.default_rng(np.random.SeedSequence([g, 17, 1]))
    C, Q, K, SN = [], [], [], []
    for i in range(N_WORDS):
        # fixed window order (sense 0 block, then sense 1 block); the condition only sets the center label of each position
        w = 10 + i; lab = {s: np.empty(PER_SENSE, np.int64) for s in (0, 1)}; ptr = {0: 0, 1: 0}
        for r in range(4):
            major = 0 if r < 2 else 1
            for s, cnt in ((major, m), (1 - major, n)):
                lab[s][ptr[s]:ptr[s] + cnt] = S.N_CENTERS + 4*i + r; ptr[s] += cnt
        assert ptr == {0: PER_SENSE, 1: PER_SENSE}
        for s in (0, 1):
            for j in range(PER_SENSE):
                q, kk = _window(rng, td[w, s]); C.append(int(lab[s][j])); Q.append(q); K.append(kk); SN.append(s)
    erng = np.random.default_rng(np.random.SeedSequence([g, 17, 2]))
    EC, EQ, EK, ES = [], [], [], []
    for i in range(N_WORDS):
        for r in range(4):
            major = 0 if r < 2 else 1
            for _ in range(S.N_EVAL):
                s = major if erng.random() < m/PER_CENTER else 1 - major; q, kk = _window(erng, td[10 + i, s])
                EC.append(S.N_CENTERS + 4*i + r); EQ.append(q); EK.append(kk); ES.append(0 if s == major else 1)
    data = {}
    for split, (c, q, k, s) in (('train', (C, Q, K, SN)), ('eval', (EC, EQ, EK, ES))):
        mm = len(c); off = int(base[f'{split}_doc'].max()) + 1
        data[f'{split}_center'] = np.concatenate([base[f'{split}_center'], np.array(c, np.int64)])
        data[f'{split}_cues'] = np.concatenate([base[f'{split}_cues'], np.array(q, np.int64)])
        data[f'{split}_k'] = np.concatenate([base[f'{split}_k'], np.array(k, np.int64)])
        data[f'{split}_sense'] = np.concatenate([base[f'{split}_sense'], np.array(s, np.int64)])   # train: true sense of word; eval: 0 major / 1 minor
        data[f'{split}_doc'] = np.concatenate([base[f'{split}_doc'], off + np.arange(mm, dtype=np.int64)])
    major = np.array([0 if r < 2 else 1 for i in range(N_WORDS) for r in range(4)])
    words = np.repeat(np.arange(10, 20), 4)
    data['group'] = np.concatenate([base['group'], np.full(N_EXTRA, 3 if cond == 'pure' else 4, np.int64)])
    data['true_prev'] = np.concatenate([base['true_prev'], np.tile([m/PER_CENTER, n/PER_CENTER], (N_EXTRA, 1))])
    data['true_dist'] = np.concatenate([td, np.stack([np.stack([td[w, a], td[w, 1 - a]]) for w, a in zip(words, major)])])
    return data


def data_hash(data):
    return hashlib.sha256('|'.join(f'{k}:{sha_array(data[k])}' for k in sorted(data)).encode()).hexdigest()


def train_sha(center, cues):
    return hashlib.sha256(np.asarray(center, np.int64).tobytes() + np.asarray(cues, np.int64).tobytes()).hexdigest()


def run_name(arm, g, cond, seed):
    return f'ising-b-p17-{arm}-g{g}-{cond}-seed{seed}'


def jobs():
    return [(g, c, a, s) for g in GENS for c in CONDS for a in ARMS for s in SEEDS]


# ---------------------------------------------------------------- logging (shared by local and Modal paths)

def log_training(arm, g, cond, seed, res, device_class, backend_note, extra_tags=None):
    if arm not in ARMS or g not in GENS or cond not in CONDS or seed not in SEEDS:
        raise ValueError('outside the frozen set')
    dh = data_hash(generate17(g, cond)); hist = res['history']
    contract = RunContract('classical', device_class, f'Pindaan 17 anchor purity: {arm} from scratch, synthetic cond={cond}',
                           'IB: score(c|w,h)=b_c+logsumexp_u[logq_c(u)+(a_w+h kappa_w).u]; B2: softmax(e_c.t_wz+b_c) mixture; loss = leave-one-out held-out-cue CE',
                           'selector h in {-1,+1}; leaf spins {-1,+1}^6' if arm == 'IB2' else 'classical mixture z in {0,1}', 'beta=1 absorbed',
                           f'exact enumeration; Adam .01 clip 5; {UPDATES} updates batch 128', seed, dh,
                           f'synthetic generator g={g} cond={cond}: TRAIN windows only; EVAL unread in training; holdout, PW and SemCor untouched',
                           'star: selector + k leaf blocks of 6 spins' if arm == 'IB2' else 'no graph (classical)',
                           f'classical float64 reference; {backend_note}')
    config = {'arm': arm, 'generator_seed': g, 'condition': cond, 'seed': seed, 'n_centers': N_C, 'n_cues': N_Q, 'updates': UPDATES,
              'data_hash': dh, 'env': res['env'], 'device_class': device_class, 'backend': backend_note, 'semcor_read': False}
    mlflow.set_tracking_uri(tracking_uri()); mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=run_name(arm, g, cond, seed)) as run:
        mlflow.set_tags({'stage': STAGE, 'arm': arm, 'seed': str(seed), 'generator_seed': str(g), 'condition': cond, 'data_hash': dh,
                         'device_class': device_class, 'semcor_read': 'false', **(extra_tags or {})})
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
    data = generate17(g, cond)
    res = train_core(arm, seed, data['train_center'], data['train_cues'], N_C, N_Q)
    return log_training(arm, g, cond, seed, res, 'cpu_gpu_simulator', 'local CPU')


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


# ---------------------------------------------------------------- evaluation and decision (§17.3-17.4)

def extra_auc(P, data):
    """Descriptive: AUC_bal on extra centers that carry two senses (p75, mixed); None for pure."""
    ec, es, ed = data['eval_center'], data['eval_sense'], data['eval_doc']; rng = np.random.default_rng(PAIR_SEED + 17); out = []
    for w in np.flatnonzero(data['group'] == 4):
        idx = np.flatnonzero(ec == w); same, diff = sample_pairs(es[idx], ed[idx], rng); Q = P[idx]
        out.append(auc(tv_sim(Q, same), tv_sim(Q, diff)))
    return float(np.mean(out)) if out else None


def kappa_norm(p, centers):
    return float(np.mean(np.linalg.norm(np.asarray(p['kappa'])[centers], axis=1))) if 'kappa' in p else None


def decide_rule(cells):
    """cells[(g, cond)] = {'oracle': float, 'ib': float (seed-mean IB2 AUC_bal 50:50)}; only pure and mixed decide."""
    gate = {k: v['ib'] - .5 >= .5*(v['oracle'] - .5) for k, v in cells.items()}
    delta = {g: cells[(g, 'pure')]['ib'] - cells[(g, 'mixed')]['ib'] for g in GENS}
    d = {'gate_i': {f'{g}:{c}': gate[(g, c)] for g, c in cells}, 'delta': {str(g): v for g, v in delta.items()},
         'mean_delta': float(np.mean(list(delta.values()))), 'n_delta_pos': int(sum(v > 0 for v in delta.values())),
         'pure_pass': int(sum(gate[(g, 'pure')] for g in GENS)), 'mixed_pass': int(sum(gate[(g, 'mixed')] for g in GENS))}
    if any(v['oracle'] < .90 for v in cells.values()):
        return 'generator_invalid', d
    if d['pure_pass'] < 4:
        return 'anchor_not_replicated', d
    if len(GENS) - d['mixed_pass'] >= 4 and d['n_delta_pos'] == 5 and d['mean_delta'] >= .10:
        return 'purity_needed', d
    if d['mixed_pass'] >= 4 and abs(d['mean_delta']) < .05:
        return 'purity_not_needed', d
    if d['n_delta_pos'] >= 4 and d['mean_delta'] >= .05:
        return 'purity_helps_partially', d
    return 'purity_ambiguous', d


def decide():
    mlflow.set_tracking_uri(tracking_uri()); client = MlflowClient(); exp = client.get_experiment_by_name(EXPERIMENT)
    cells, per, costs = {}, {}, []
    extra = np.arange(S.N_CENTERS, N_C); orig1 = np.arange(0, 10)
    for g in GENS:
        for cond in CONDS:
            data = generate17(g, cond); dh = data_hash(data); ec, eu = data['eval_center'], data['eval_cues']; pairs = make_pairs(data)
            g50 = [w for w in pairs if data['group'][w] == 1]; g90 = [w for w in pairs if data['group'][w] == 2]
            assert g50 == list(range(10, 20)) and g90 == list(range(20, 30))
            o = {w: aucs(oracle_posterior(data), pairs, w) for w in pairs}
            rec = {'data_hash': dh, 'oracle': {f'{nm}:{ty}': float(np.mean([o[w][ty] for w in ws])) for nm, ws in (('50:50', g50), ('90:10', g90)) for ty in ('bal', 'aa', 'bb')}}
            for arm in ARMS:
                for seed in SEEDS:
                    run, res, p = load_checkpoint(client, exp, arm, g, cond, seed, dh); f = model(arm, seed, N_C, N_Q)[0]
                    post, ce, _ = evaluate(f, p, ec, eu); a = {w: aucs(post, pairs, w) for w in pairs}
                    m = {f'{nm}:{ty}': float(np.mean([a[w][ty] for w in ws])) for nm, ws in (('50:50', g50), ('90:10', g90)) for ty in ('bal', 'aa', 'bb')}
                    m.update(run_id=run.info.run_id, ce_orig=float(ce[ec < S.N_CENTERS].mean()),
                             spurious_one_sense_orig=spurious_split(post, data, [0]),
                             spurious_extra_pure=spurious_split(post, data, [3]) if cond == 'pure' else None,
                             extra_auc_bal=extra_auc(post, data), kappa_extra=kappa_norm(p, extra), kappa_orig_one_sense=kappa_norm(p, orig1),
                             device_class=run.data.tags.get('device_class'))
                    rec[f'{arm}:{seed}'] = m; costs.append({'run': run_name(arm, g, cond, seed), 'seconds': res['elapsed_seconds'], 'device_class': m['device_class']})
            per[f'{g}:{cond}'] = rec
            cells[(g, cond)] = {'oracle': rec['oracle']['50:50:bal'], 'ib': float(np.mean([rec[f'IB2:{s}']['50:50:bal'] for s in SEEDS]))}
    verdict, d = decide_rule(cells)
    mean = lambda arm, cond, key: float(np.mean([per[f'{g}:{cond}'][f'{arm}:{s}'][key] for g in GENS for s in SEEDS]))
    desc = {f'{arm}_{cell}_{cond}': mean(arm, cond, cell) for arm in ARMS for cond in CONDS for cell in ('50:50:bal', '90:10:bal', '90:10:aa', '90:10:bb', 'ce_orig')}
    desc.update({f'IB2_{k}_{cond}': mean('IB2', cond, k) for cond in CONDS for k in ('kappa_extra', 'kappa_orig_one_sense', 'spurious_one_sense_orig')})
    desc.update({f'{arm}_extra_auc_bal_{cond}': mean(arm, cond, 'extra_auc_bal') for arm in ARMS for cond in ('p75', 'mixed')})
    desc['IB2_spurious_extra_pure'] = mean('IB2', 'pure', 'spurious_extra_pure')
    desc['IB2_p75_by_g'] = {str(g): cells[(g, 'p75')]['ib'] for g in GENS}
    desc['B2_delta_pure_mixed_by_g'] = {str(g): float(np.mean([per[f'{g}:pure'][f'B2:{s}']['50:50:bal'] - per[f'{g}:mixed'][f'B2:{s}']['50:50:bal'] for s in SEEDS])) for g in GENS}
    desc['IB2_delta_by_g_seed'] = {f'{g}:{s}': per[f'{g}:pure'][f'IB2:{s}']['50:50:bal'] - per[f'{g}:mixed'][f'IB2:{s}']['50:50:bal'] for g in GENS for s in SEEDS}
    result = {'verdict': verdict, 'decision': d, 'cells': {f'{g}:{c}': v for (g, c), v in cells.items()}, 'descriptive': desc, 'per_cell': per, 'costs': costs}
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name='ising-b-p17-decision') as run:
        mlflow.set_tags({'stage': STAGE, 'semcor_read': 'false', 'training': 'none', 'verdict': verdict})
        log_contract(mlflow, RunContract('classical', 'cpu_gpu_simulator', 'Pindaan 17 anchor purity decision (evaluation only)',
                     '1 - TV selector posterior similarity; R3 gate (i)', 'selector h in {-1,+1}', 'beta=1 absorbed', 'exact enumeration', PAIR_SEED,
                     ','.join(v['data_hash'] for v in per.values()), 'synthetic EVAL windows (5 generators x 3 conditions)', 'star selector + leaf blocks',
                     'classical reference only; generator is unit of analysis (5 clusters)'), {'verdict': verdict})
        mlflow.log_dict(result, 'results.json'); mlflow.log_artifact(str(Path(__file__)), 'source_snapshot')
        print('RUN', run.info.run_id); print(json.dumps({'verdict': verdict, 'decision': d, 'cells': result['cells'], 'descriptive': desc}, indent=1))


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'train-local':
        train_local(int(sys.argv[2]), sys.argv[3], sys.argv[4], int(sys.argv[5]))
    elif cmd == 'decide':
        decide()
    else:
        raise SystemExit(__doc__)
