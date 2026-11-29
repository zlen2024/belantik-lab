"""Diagnostik D17a (descriptive, no training): anchor index of two-origin targets in TRAIN windows.

For a target w with origins o in {0,1} (sense / pseudoword origin):
  N        = min(min(n_0, n_1) // 2, 300); targets with N < 50 are skipped.
  profiles : each origin's windows are split at random into a profile half (N) and a copy half (N);
             P_{w,o} = cue-token distribution of the profile half.
  s(c, o)  = TV(P_c, P_{w,1-o}) - TV(P_c, P_{w,o})        (>0: center c looks like origin o, not the other one)
  ceiling  = s(copy_o, o), the value for a perfect pure anchor (fresh windows of origin o itself)
  A(w, o)  = max over candidate centers c of s(c, o); each candidate profile uses N random windows of c
  I(w, o)  = A / ceiling;   I_null = same with origin labels permuted within w (same N, same candidates)
Candidates: centers with >= N TRAIN windows, excluding every target/control center.
Reported per target: mean over o of I and I_null, and the purity-normalised best candidate.

Commands (project root, .venv python):
  calibrate     synthetic P16 independent and P17 pure/p75/mixed (first generator of each), logged to MLflow
  pw3b          pw3b PW-TRAIN (the R4 200k subsample; train_* keys only, PW-EVAL not read), logged to MLflow
"""
from pathlib import Path
import json, sys
import mlflow, numpy as np
from mlflow.tracking import MlflowClient
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from word_energy.tracking import RunContract, log_contract, tracking_uri

EXPERIMENT = 'word-energy-sense-mechanism-gate'; SEED = 1717; N_MAX = 300; N_MIN = 50


def profile(cues, V):
    c = cues[cues >= 0]; return np.bincount(c, minlength=V)/max(len(c), 1)


def tv_rows(M, q):
    return .5*np.abs(M - q[None]).sum(1)


def anchor_index(center, cues, origin_idx, candidates, V, rng):
    """origin_idx: (idx_origin0, idx_origin1) window indices of one target. Returns dict or None if too few windows."""
    n = min(min(len(origin_idx[0]), len(origin_idx[1]))//2, N_MAX)
    if n < N_MIN:
        return None
    by_c = {c: np.flatnonzero(center == c) for c in candidates}
    cand = [c for c in candidates if len(by_c[c]) >= n]
    M = np.stack([profile(cues[rng.choice(by_c[c], n, replace=False)], V) for c in cand])

    def score(i0, i1):
        halves = [rng.permutation(i) for i in (i0, i1)]
        P = [profile(cues[h[:n]], V) for h in halves]; copy = [profile(cues[h[n:2*n]], V) for h in halves]
        out = []
        for o in (0, 1):
            s = tv_rows(M, P[1 - o]) - tv_rows(M, P[o]); ceil = float(.5*np.abs(copy[o] - P[1 - o]).sum() - .5*np.abs(copy[o] - P[o]).sum())
            out.append({'A': float(s.max()), 'ceiling': ceil, 'I': float(s.max()/ceil) if ceil > 0 else None, 'best': int(cand[int(s.argmax())])})
        return out
    real = score(*origin_idx)
    both = np.concatenate(origin_idx); perm = rng.permutation(both)
    null = score(perm[:len(origin_idx[0])], perm[len(origin_idx[0]):])
    I = [r['I'] for r in real]; In = [r['A']/real[o]['ceiling'] if real[o]['ceiling'] > 0 else None for o, r in enumerate(null)]
    return {'n': n, 'n_candidates': len(cand), 'I_mean': float(np.mean(I)) if None not in I else None,
            'I_null_mean': float(np.mean(In)) if None not in In else None, 'per_origin': real, 'null': null}


def _log(name, payload, limits, data_desc, data_ref):
    mlflow.set_tracking_uri(tracking_uri()); mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=name) as run:
        mlflow.set_tags({'stage': 'd17a', 'training': 'none', 'semcor_read': 'false', 'pw_eval_read': 'false'})
        log_contract(mlflow, RunContract('classical', 'cpu_gpu_simulator', 'D17a anchor index (descriptive diagnostic)', 'TV between cue profiles; no energy model',
                     'token IDs', 'not applicable', 'random halves and subsamples', SEED, data_ref, data_desc, 'no graph', limits), {'n_targets': len(payload['targets'])})
        mlflow.log_dict(payload, 'results.json'); mlflow.log_artifact(str(Path(__file__)), 'source_snapshot')
        print('RUN', run.info.run_id)


def summarise(rows):
    ok = [r for r in rows if r['res'] and r['res']['I_mean'] is not None]
    groups = sorted({r['group'] for r in ok})
    return {g: {'n': len(v), 'I_median': float(np.median([r['res']['I_mean'] for r in v])), 'I_null_median': float(np.median([r['res']['I_null_mean'] for r in v])),
                'I_mean': float(np.mean([r['res']['I_mean'] for r in v])), 'I_null_mean': float(np.mean([r['res']['I_null_mean'] for r in v]))}
            for g in groups for v in [[r for r in ok if r['group'] == g]]}


def calibrate():
    from scripts import run_ising_b_shared as H, run_ising_b_purity as P
    rng = np.random.default_rng(SEED); rows = []
    sets = [('P16-independent', H.generate16(H.GENS[0], 'independent'))] + [(f'P17-{c}', P.generate17(P.GENS[0], c)) for c in P.CONDS]
    for label, D in sets:
        ce, cu, se = D['train_center'], D['train_cues'], D['train_sense']; V = cu.max() + 1
        targets = list(range(10, 20)); cands = [c for c in range(len(D['group'])) if c not in targets]
        for w in targets:
            idx = np.flatnonzero(ce == w)
            rows.append({'group': label, 'target': int(w), 'res': anchor_index(ce, cu, (idx[se[idx] == 0], idx[se[idx] == 1]), cands, V, rng)})
    payload = {'summary': summarise(rows), 'targets': rows}
    print(json.dumps(payload['summary'], indent=1)); _log('d17a-anchor-index-calibration', payload, 'synthetic only; 50:50 centers 10-19; N <= 300 per origin half',
                                                         'synthetic TRAIN (P16 g=20261201 independent; P17 g=20261211 pure/p75/mixed)', 'generators')


def pw3b():
    from scripts.build_pseudoword_training_windows import V3B_RUN, SEED as SUB_SEED, N_TRAIN, V
    client = MlflowClient(tracking_uri()); info = json.loads(Path(client.download_artifacts(V3B_RUN, 'fixture.json')).read_text())
    with np.load(client.download_artifacts(V3B_RUN, 'dataset/pseudoword_v3b_windows.npz'), allow_pickle=False) as z:
        tc, tq, tt, to = (z[f'train_{k}'] for k in ('center', 'cues', 'target', 'origin'))      # train_* only; eval_* never accessed
    from word_energy.text8_development import sha_array
    for k, a in (('train_center', tc), ('train_cues', tq), ('train_target', tt), ('train_origin', to)):
        if sha_array(a) != info['hashes'][k]:
            raise ValueError(f'{k} hash mismatch')
    sub = np.sort(np.random.default_rng(SUB_SEED).choice(len(tc), N_TRAIN, replace=False))          # same 200k PW-TRAIN subsample as R4
    ce, cu, tg, og = tc[sub], tq[sub], tt[sub], to[sub]
    targets = [(p['a'], 'random:' + p['stratum'], p['a_word'] + '/' + p['b_word']) for p in info['pairs']] + \
              [(c['a'], 'control:' + c['stratum'], c['word']) for c in info['controls']]
    excl = {t for t, _, _ in targets}; cands = [c for c in range(V) if c not in excl]; rng = np.random.default_rng(SEED); rows = []
    for t, group, label in targets:
        idx = np.flatnonzero((ce == t) & (tg == t))
        res = anchor_index(ce, cu, (idx[og[idx] == 0], idx[og[idx] == 1]), cands, V, rng)
        if res:
            for r in res['per_origin']:
                r['best_word_id'] = r.pop('best')
        rows.append({'group': group, 'target': label, 'n_windows': int(len(idx)), 'res': res})
    payload = {'summary': summarise(rows), 'targets': rows}
    print(json.dumps(payload['summary'], indent=1))
    _log('d17a-anchor-index-pw3b', payload, 'descriptive; candidate profiles from merged corpus; controls are random splits (null by construction)',
         'pw3b 200k PW-TRAIN (R4 subsample, seed 20261128); train_* keys only; PW-EVAL, holdout and SemCor untouched', V3B_RUN)


if __name__ == '__main__':
    {'calibrate': calibrate, 'pw3b': pw3b}[sys.argv[1]]()
