"""Diagnostik D19 (spec frozen in SENSE_MECHANISM_GATE_PROTOCOL.md, commit 4cee883): article-split anchor contrast.

  r(c) = <P_c - m, d> / <(P_{w,0} - P_{w,1})/2, d>   (copy of origin 0 -> 1, origin 1 -> -1, mixture p -> 2p-1)
  g(c) = <P_c - m, d/|d|>                             (raw, no denominator; used for the permutation null)
d is estimated on the select half A; m and the denominator on the evaluation half B. Candidates c0/c1 = argmax/argmin r^A.
R_w = (r^B(c0) - r^B(c1))/2 and G_w likewise, averaged over 20 article splits x 2 directions.

Commands (project root, .venv python):
  synthetic     P17 g=20261211 sanity check (pure ~1, p75 ~.5, mixed ~0), logged to MLflow
  pw3b          full PW-TRAIN pool (train_* keys only), injections, 100-permutation null, R4 correlation; logged to MLflow
"""
from pathlib import Path
import json, sys, time
import mlflow, numpy as np
from mlflow.tracking import MlflowClient
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from word_energy.tracking import RunContract, log_contract, tracking_uri

EXPERIMENT = 'word-energy-sense-mechanism-gate'; N_SPLITS = 20; N_PERM = 100; N_INJ = 100; MIN_CAND = 50; MIN_LEFT = 20
V3B_RUN = 'de1e071003594d52a4f055e71a885cfd'
INJ = {'pure0': (100, 0), 'pure1': (0, 100), 'p75_0': (75, 25), 'p75_1': (25, 75), 'mixed': (50, 50)}   # (origin-0, origin-1) windows
INJ_SIGN = {'pure0': 1, 'pure1': -1, 'p75_0': 1, 'p75_1': -1, 'mixed': 1}


def counts(cues, V):
    c = cues[cues >= 0]; return np.bincount(c, minlength=V).astype(float)


def prof(x):
    s = x.sum(); return x/s if s > 0 else x


def center_counts(center, cues, idx, n_centers, V):
    M = np.zeros((n_centers, V)); cc = np.repeat(center[idx], cues.shape[1]); q = cues[idx].ravel(); ok = q >= 0
    np.add.at(M, (cc[ok], q[ok]), 1.0); return M


def article_splits(docs, n_splits=N_SPLITS):
    u = np.unique(docs); out = []
    for s in range(1, n_splits + 1):
        rng = np.random.default_rng(np.random.SeedSequence([19, s])); perm = rng.permutation(u); h = len(u)//2
        out.append((set(perm[:h].tolist()), set(perm[h:].tolist())))
    return out


def r_scores(Pc, P0, P1, d):
    """r and g for rows of Pc given origin profiles on the same half and a fixed direction d."""
    m = (P0 + P1)/2; num = (Pc - m)@d; den = ((P0 - P1)/2)@d; nd = np.linalg.norm(d)
    return (num/den if den != 0 else np.full(len(Pc), np.nan)), (num/nd if nd > 0 else np.zeros(len(Pc)))


def one_direction(PcA, PcB, A0, A1, B0, B1, inj=None):
    """Select on A, evaluate on B. inj: optional (row_A, row_B) profiles of an injected center appended to the candidates."""
    if inj is not None:
        PcA = np.vstack([PcA, inj[0]]); PcB = np.vstack([PcB, inj[1]])
    d = A0 - A1; rA, _ = r_scores(PcA, A0, A1, d); c0, c1 = int(np.nanargmax(rA)), int(np.nanargmin(rA))
    rB, gB = r_scores(PcB, B0, B1, d)
    out = {'R': .5*(rB[c0] - rB[c1]), 'G': .5*(gB[c0] - gB[c1]), 'c0': c0, 'c1': c1}
    if inj is not None:
        k = len(PcA) - 1; out.update(r_inj=float(rB[k]), picked0=c0 == k, picked1=c1 == k)
    return out


def target_windows(origin, doc, half):
    return np.isin(doc, list(half))


def score_target(Mh, cand_h, wcue, worig, wdoc, splits, V, rng=None, inject=None):
    """Mh[s][h]: candidate count matrices per split/half; cand_h[s]: candidate row ids. Returns mean R, G (and injection stats)."""
    Rs, Gs, inj_r, inj_pick = [], [], [], []
    for s, halves in enumerate(splits):
        sel = [np.isin(wdoc, list(h)) for h in halves]
        for a, b in ((0, 1), (1, 0)):
            prof_w = {}
            removed = {}
            if inject is not None:
                n0, n1 = INJ[inject]; ok = True
                for h in (a, b):
                    take = []
                    for o, n in ((0, n0), (1, n1)):
                        pool = np.flatnonzero(sel[h] & (worig == o))
                        if len(pool) < n + MIN_LEFT:
                            ok = False; break
                        take.append(rng.choice(pool, n, replace=False))
                    if not ok:
                        break
                    removed[h] = np.concatenate(take)
                if not ok:
                    continue
            for h in (a, b):
                keep = sel[h].copy()
                if h in removed:
                    keep[removed[h]] = False
                prof_w[h] = [prof(counts(wcue[keep & (worig == o)], V)) for o in (0, 1)]
            PcA = Mh[s][a]; PcB = Mh[s][b]
            inj = None if inject is None else tuple(prof(counts(wcue[removed[h]], V)) for h in (a, b))
            r = one_direction(PcA, PcB, *prof_w[a], *prof_w[b], inj)
            Rs.append(r['R']); Gs.append(r['G'])
            if inject is not None:
                inj_r.append(INJ_SIGN[inject]*r['r_inj']); inj_pick.append((r['picked0'] if INJ_SIGN[inject] > 0 else r['picked1']))
    out = {'R': float(np.nanmean(Rs)) if Rs else None, 'G': float(np.mean(Gs)) if Gs else None, 'n_dirs': len(Rs)}
    if inject is not None:
        out.update(r_inj=float(np.mean(inj_r)) if inj_r else None, recovered=float(np.mean(inj_pick)) if inj_pick else None)
    return out


def prepare(center, cues, doc, targets, n_centers, V):
    """Per split: candidate count matrices for both halves (row-normalised) and eligible candidate ids."""
    splits = article_splits(doc); Mh, cand_h = [], []; excl = set(targets)
    for halves in splits:
        mats = []; ns = []
        for h in halves:
            idx = np.flatnonzero(np.isin(doc, list(h))); C = center_counts(center, cues, idx, n_centers, V); mats.append(C)
            ns.append(np.bincount(center[idx], minlength=n_centers))
        ok = np.array([c for c in range(n_centers) if c not in excl and ns[0][c] >= MIN_CAND and ns[1][c] >= MIN_CAND])
        Mh.append([C[ok]/np.maximum(C[ok].sum(1, keepdims=True), 1) for C in mats]); cand_h.append(ok)       # candidate rows only
    return splits, Mh, cand_h


def _log(name, payload, data_ref, data_desc, limits):
    mlflow.set_tracking_uri(tracking_uri()); mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=name) as run:
        mlflow.set_tags({'stage': 'd19', 'training': 'none', 'semcor_read': 'false', 'pw_eval_read': 'false'})
        log_contract(mlflow, RunContract('classical', 'cpu_gpu_simulator', 'D19 article-split anchor contrast (descriptive diagnostic)',
                     'projection of cue profiles on the origin contrast; no energy model', 'token IDs', 'not applicable', 'article splits and permutations',
                     19, data_ref, data_desc, 'no graph', limits), {'n_targets': len(payload.get('targets', []))})
        mlflow.log_dict(payload, 'results.json'); mlflow.log_artifact(str(Path(__file__)), 'source_snapshot')
        print('RUN', run.info.run_id)


def synthetic():
    from scripts import run_ising_b_purity as P
    out = {}
    for cond in P.CONDS:
        D = P.generate17(P.GENS[0], cond); ce, cu, se, dc = D['train_center'], D['train_cues'], D['train_sense'], D['train_doc']
        targets = list(range(10, 20)); splits, Mh, cand_h = prepare(ce, cu, dc, targets, P.N_C, P.N_Q); R = []
        for w in targets:
            i = np.flatnonzero(ce == w); R.append(score_target(Mh, cand_h, cu[i], se[i], dc[i], splits, P.N_Q)['R'])
        out[cond] = {'R_median': float(np.median(R)), 'R': R}
    print(json.dumps({k: v['R_median'] for k, v in out.items()}, indent=1))
    _log('d19-anchor-contrast-synthetic', {'synthetic': out}, 'P17 g=20261211', 'synthetic TRAIN, centers 10-19', 'sanity check only')
    return out


def pw3b():
    from word_energy.text8_development import sha_array
    from scripts.build_pseudoword_training_windows import V
    client = MlflowClient(tracking_uri()); info = json.loads(Path(client.download_artifacts(V3B_RUN, 'fixture.json')).read_text())
    with np.load(client.download_artifacts(V3B_RUN, 'dataset/pseudoword_v3b_windows.npz'), allow_pickle=False) as z:
        tc, tq, tt, to, td = (z[f'train_{k}'] for k in ('center', 'cues', 'target', 'origin', 'doc'))      # eval_* never accessed
    for k, a in (('train_center', tc), ('train_cues', tq), ('train_target', tt), ('train_origin', to), ('train_doc', td)):
        if sha_array(a) != info['hashes'][k]:
            raise ValueError(f'{k} hash mismatch')
    targets = [(p['a'], 'random', p['stratum'], p['a_word'] + '/' + p['b_word']) for p in info['pairs']] + \
              [(c['a'], 'control', c['stratum'], c['word']) for c in info['controls']]
    t0 = time.monotonic(); splits, Mh, cand_h = prepare(tc, tq, td, [t for t, *_ in targets], V, V)
    print('prepared', round(time.monotonic() - t0, 1), 's; candidates per split', [len(c) for c in cand_h][:3], flush=True)
    rows = []
    for t, kind, stratum, label in targets:
        i = np.flatnonzero((tc == t) & (tt == t)); wq, wo, wd = tq[i], to[i], td[i]
        real = score_target(Mh, cand_h, wq, wo, wd, splits, V)
        prng = np.random.default_rng(np.random.SeedSequence([19, 0, int(t)])); nullG = []
        for _ in range(N_PERM):
            nullG.append(score_target(Mh, cand_h, wq, prng.permutation(wo), wd, splits, V)['G'])
        row = {'target': label, 'kind': kind, 'stratum': stratum, 'n': [int((wo == 0).sum()), int((wo == 1).sum())], **real,
               'G_null_p95': float(np.percentile(nullG, 95)), 'G_pct_in_null': float(np.mean(np.array(nullG) < real['G'])),
               'detected': bool(real['G'] > np.percentile(nullG, 95))}
        if kind == 'random':
            irng = np.random.default_rng(np.random.SeedSequence([19, 1, int(t)]))
            row['inject'] = {k: score_target(Mh, cand_h, wq, wo, wd, splits, V, irng, k) for k in INJ}
        rows.append(row); print(json.dumps({k: row[k] for k in ('target', 'stratum', 'R', 'G', 'G_null_p95', 'detected')}), flush=True)
    summary = {}
    for st in ('50:50', '70:30', '90:10'):
        rs = [r for r in rows if r['kind'] == 'random' and r['stratum'] == st]
        inj = {k: float(np.median([r['inject'][k]['r_inj'] for r in rs if r['inject'][k]['r_inj'] is not None])) for k in INJ}
        inj_cov = {k: int(sum(r['inject'][k]['r_inj'] is not None for r in rs)) for k in INJ}
        rec = {k: float(np.median([r['inject'][k]['recovered'] for r in rs if r['inject'][k]['recovered'] is not None])) for k in INJ}
        pure = (inj['pure0'] + inj['pure1'])/2; p75 = (inj['p75_0'] + inj['p75_1'])/2; mix = inj['mixed']; R = float(np.median([r['R'] for r in rs]))
        lo, hi = (mix + p75)/2, (p75 + pure)/2
        summary[st] = {'n': len(rs), 'R_median': R, 'inj_pure': pure, 'inj_p75': p75, 'inj_mixed': mix, 'inj_coverage': inj_cov, 'inj_recovered_median': rec,
                       'band_lo': lo, 'band_hi': hi, 'reading': 'tiada atau lemah' if R < lo else ('separa, setara p75' if R < hi else 'seperti anchor tulen'),
                       'detected_rate': float(np.mean([r['detected'] for r in rs]))}
    ctrl = [r for r in rows if r['kind'] == 'control']; ctrl_rate = float(np.mean([r['detected'] for r in ctrl]))
    summary['control'] = {'n': len(ctrl), 'detected_rate': ctrl_rate, 'R_median': float(np.median([r['R'] for r in ctrl])), 'valid': ctrl_rate <= .20}
    r4 = None
    runs = client.search_runs([client.get_experiment_by_name(EXPERIMENT).experiment_id], "tags.mlflow.runName = 'ising-b-r4-pindaan15'", order_by=['start_time DESC'])
    if runs:
        from scipy.stats import spearmanr
        per = {p['target']: p for p in json.loads(Path(client.download_artifacts(runs[0].info.run_id, 'results.json')).read_text())['per_target'] if p.get('included')}
        pairs = [(r['R'], per[r['target']]['auc_IB2s_bal'], per[r['target']]['auc_B2_bal']) for r in rows if r['kind'] == 'random' and r['target'] in per]
        if pairs:
            a = np.array(pairs); r4 = {'n': len(a), 'source_run': runs[0].info.run_id, 'spearman_R_vs_IB2s_auc_bal': float(spearmanr(a[:, 0], a[:, 1])[0]),
                                       'spearman_R_vs_B2_auc_bal': float(spearmanr(a[:, 0], a[:, 2])[0])}
    summary['r4_correlation'] = r4
    print(json.dumps(summary, indent=1))
    _log('d19-anchor-contrast-pw3b', {'summary': summary, 'targets': rows}, V3B_RUN,
         'full PW-TRAIN pool (549,911 windows, 270 articles); train_* keys only; PW-EVAL, holdout and SemCor untouched',
         'descriptive; projection on origin contrast is a corpus statistic, not evidence that IB uses it; R4 correlation from logged results only')


if __name__ == '__main__':
    {'synthetic': synthetic, 'pw3b': pw3b}[sys.argv[1]]()
