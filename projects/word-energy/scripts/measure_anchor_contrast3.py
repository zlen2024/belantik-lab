"""Diagnostik D19b (spec frozen in SENSE_MECHANISM_GATE_PROTOCOL.md, commit 49c971a): three-way article-split calibration.

Per split s (SeedSequence([191, s])) the articles are cut into thirds; the three cyclic role rotations (S, D, E) give 60 directions:
  select on S:   c0/c1 = argmax/argmin <P_c^S - m^S, d_S>,   d_S = S0 - S1
  direction D:   d_D = D0 - D1
  evaluate on E: r^E(c) = <P_c^E - m^E, d_D> / <(E0 - E1)/2, d_D>,   g^E(c) = <P_c^E - m^E, d_D/|d_D|>
A direction is valid iff cos(d_D, d_E) >= .20 and the E denominator > 0. R3/G3 = median over valid directions of the pair statistic.

Commands (project root, .venv python):
  synthetic     V0: P17 g=20261211, centers 10-19 (pure / p75 / mixed), logged to MLflow
  pw3b          full PW-TRAIN pool (train_* keys only): targets, injections, within-article and window nulls, controls, gates
"""
from pathlib import Path
import json, sys, time
import mlflow, numpy as np
from mlflow.tracking import MlflowClient
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import measure_anchor_contrast as M
from word_energy.tracking import RunContract, log_contract, tracking_uri

EXPERIMENT = M.EXPERIMENT; V3B_RUN = M.V3B_RUN; R4_RUN = '480712b031e54215bdc4f35ef5ac3bce'
N_SPLITS = 20; N_PERM = 100; MIN_CAND = 40; N_INJ = 40; MIN_LEFT = 20; COS_MIN = .20; MIN_VALID = 30; MIN_MIXED_FRAC = .20
INJ = {'pure': ((40, 0), (0, 40)), 'p75': ((30, 10), (10, 30)), 'mixed': ((20, 20), (20, 20))}   # two mirrored centers (origin-0, origin-1 windows)
ROT = ((0, 1, 2), (1, 2, 0), (2, 0, 1))                                                              # (S, D, E) thirds


def thirds(docs, n_splits=N_SPLITS):
    u = np.unique(docs); out = []
    for s in range(1, n_splits + 1):
        perm = np.random.default_rng(np.random.SeedSequence([191, s])).permutation(u); k = len(u)//3
        out.append((set(perm[:k].tolist()), set(perm[k:2*k].tolist()), set(perm[2*k:].tolist())))
    return out


def prepare(center, cues, doc, targets, n_centers, V):
    """Per split: row-normalised candidate count matrices for each third (candidates with >= MIN_CAND windows in every third)."""
    splits = thirds(doc); Mt, cand = [], []; excl = set(targets)
    for parts in splits:
        mats, ns = [], []
        for t in parts:
            idx = np.flatnonzero(np.isin(doc, list(t))); mats.append(M.center_counts(center, cues, idx, n_centers, V))
            ns.append(np.bincount(center[idx], minlength=n_centers))
        ok = np.array([c for c in range(n_centers) if c not in excl and all(n[c] >= MIN_CAND for n in ns)])
        Mt.append([C[ok]/np.maximum(C[ok].sum(1, keepdims=True), 1) for C in mats]); cand.append(ok)
    return splits, Mt, cand


def direction(PcS, PcE, S, D, E):
    """S, D, E: (origin-0, origin-1) profiles of the target on each third. Returns validity, pair statistics and full r^E/g^E."""
    dS, dD, dE = S[0] - S[1], D[0] - D[1], E[0] - E[1]
    numS = (PcS - (S[0] + S[1])/2)@dS; c0, c1 = int(np.argmax(numS)), int(np.argmin(numS))
    nD, nE = np.linalg.norm(dD), np.linalg.norm(dE); den = .5*(dE@dD)
    cos = float(dD@dE/(nD*nE)) if nD > 0 and nE > 0 else 0.
    numE = (PcE - (E[0] + E[1])/2)@dD; rE = numE/den if den != 0 else np.full(len(PcE), np.nan); gE = numE/nD if nD > 0 else np.zeros(len(PcE))
    return {'valid': bool(cos >= COS_MIN and den > 0), 'cos': cos, 'c0': c0, 'c1': c1,
            'R': float(.5*(rE[c0] - rE[c1])), 'G': float(.5*(gE[c0] - gE[c1])), 'rE': rE}


def score_target(Mt, cand, wcue, worig, wdoc, splits, V, rng=None, inject=None):
    """Median R3/G3 over valid directions; with `inject`, two mirrored injected centers join the candidate pool in every third."""
    R, G, n_dirs, inj = [], [], 0, {'scale': [], 'picked': [], 'scale_picked': [], 'scale_unpicked': [], 'pairR': []}
    for s, parts in enumerate(splits):
        sel = [np.isin(wdoc, list(t)) for t in parts]; keep = [m.copy() for m in sel]; inj_rows = None
        if inject is not None:
            inj_rows = [[None, None] for _ in parts]; ok = True
            for t in range(3):
                pools = {o: rng.permutation(np.flatnonzero(sel[t] & (worig == o))) for o in (0, 1)}
                need = {o: sum(spec[o] for spec in INJ[inject]) for o in (0, 1)}
                if any(len(pools[o]) < need[o] + MIN_LEFT for o in (0, 1)):
                    ok = False; break
                ptr = {0: 0, 1: 0}
                for k, spec in enumerate(INJ[inject]):
                    take = np.concatenate([pools[o][ptr[o]:ptr[o] + spec[o]] for o in (0, 1)]); ptr = {o: ptr[o] + spec[o] for o in (0, 1)}
                    keep[t][take] = False; inj_rows[t][k] = M.prof(M.counts(wcue[take], V))
            if not ok:
                continue
        prof = [tuple(M.prof(M.counts(wcue[keep[t] & (worig == o)], V)) for o in (0, 1)) for t in range(3)]
        for sI, dI, eI in ROT:
            PcS, PcE = Mt[s][sI], Mt[s][eI]
            if inj_rows is not None:
                PcS = np.vstack([PcS, inj_rows[sI][0], inj_rows[sI][1]]); PcE = np.vstack([PcE, inj_rows[eI][0], inj_rows[eI][1]])
            r = direction(PcS, PcE, prof[sI], prof[dI], prof[eI]); n_dirs += 1
            if not r['valid']:
                continue
            R.append(r['R']); G.append(r['G'])
            if inj_rows is not None:
                k0, k1 = len(PcS) - 2, len(PcS) - 1; sc = (float(r['rE'][k0]), -float(r['rE'][k1])); pk = (r['c0'] == k0, r['c1'] == k1)
                inj['scale'].append(float(np.mean(sc))); inj['picked'].extend(pk); inj['pairR'].append(r['R'])
                for v, p in zip(sc, pk):
                    inj['scale_picked' if p else 'scale_unpicked'].append(v)
    out = {'R3': float(np.median(R)) if R else None, 'G3': float(np.median(G)) if G else None, 'n_valid': len(R), 'n_dirs': n_dirs,
           'eligible': len(R) >= MIN_VALID}
    if inject is not None:
        med = lambda x: float(np.median(x)) if x else None
        out.update(inj_scale=med(inj['scale']), inj_recovered=float(np.mean(inj['picked'])) if inj['picked'] else None,
                   inj_scale_picked=med(inj['scale_picked']), inj_scale_unpicked=med(inj['scale_unpicked']), inj_pairR=med(inj['pairR']))
    return out


def within_article_perm(worig, wdoc, rng):
    out = worig.copy()
    for d in np.unique(wdoc):
        i = np.flatnonzero(wdoc == d)
        if len(i) > 1:
            out[i] = worig[rng.permutation(i)]
    return out


def mixed_fraction(worig, wdoc):
    both = {d for d in np.unique(wdoc) if len(np.unique(worig[wdoc == d])) == 2}
    return float(np.mean(np.isin(wdoc, list(both))))


def article_clustered_labels(wdoc, p0, rng):
    u = np.unique(wdoc); lab = dict(zip(u.tolist(), (rng.random(len(u)) >= p0).astype(np.int64).tolist()))
    return np.array([lab[d] for d in wdoc.tolist()], dtype=np.int64)


def detection(Mt, cand, wq, wo, wd, splits, V, real_G, seed_key):
    """Within-article null (decisive) and window null (descriptive); G3 recomputed through the whole procedure."""
    frac = mixed_fraction(wo, wd); rng = np.random.default_rng(np.random.SeedSequence([191, 0, *seed_key])); wrng = np.random.default_rng(np.random.SeedSequence([191, 3, *seed_key]))
    nullA = [score_target(Mt, cand, wq, within_article_perm(wo, wd, rng), wd, splits, V)['G3'] for _ in range(N_PERM)] if frac >= MIN_MIXED_FRAC else []
    nullW = [score_target(Mt, cand, wq, wrng.permutation(wo), wd, splits, V)['G3'] for _ in range(N_PERM)]
    pa = [x for x in nullA if x is not None]; pw = [x for x in nullW if x is not None]
    return {'mixed_article_fraction': frac, 'informative': bool(frac >= MIN_MIXED_FRAC and pa and real_G is not None),
            'G_null_article_p95': float(np.percentile(pa, 95)) if pa else None, 'G_null_window_p95': float(np.percentile(pw, 95)) if pw else None,
            'detected_article': bool(pa and real_G is not None and frac >= MIN_MIXED_FRAC and real_G > np.percentile(pa, 95)),
            'detected_window': bool(pw and real_G is not None and real_G > np.percentile(pw, 95))}


# ---------------------------------------------------------------- gates (§D19b.5)

def gate_rule(syn, strata, controls):
    """syn: {'pure','mixed'} median R3; strata[st]: {'n_eligible', 'inj': {lvl: scale}, 'sel_gap_pure'}; controls: {'plain', 'clustered'} lists
    of dicts with 'informative' and 'detected_article'. Returns (reading, detail)."""
    rate = lambda rows: (sum(r['detected_article'] for r in rows if r['informative']), sum(r['informative'] for r in rows))
    pd, pn = rate(controls['plain']); cd, cn = rate(controls['clustered'])
    d = {'controls_plain': [pd, pn], 'controls_clustered': [cd, cn], 'clustered_assessable': cn > 0}
    if not (.7 <= syn['pure'] <= 1.3) or not (-.3 <= syn['mixed'] <= .3):
        return 'alat_tidak_sah_sintetik', d
    if pd > 2 or cd > 2:
        return 'alat_tidak_sah_kawalan', d
    rng_ok = {'pure': (.7, 1.3), 'p75': (.25, .75), 'mixed': (-.25, .25)}
    bad = [st for st, v in strata.items() if any(v['inj'][k] is None or not (lo <= v['inj'][k] <= hi) for k, (lo, hi) in rng_ok.items())]
    d['strata_uncalibrated'] = bad
    if len(bad) >= 2:
        return 'alat_tidak_terkalibrasi', d
    biased = [st for st, v in strata.items() if v['sel_gap_pure'] is not None and abs(v['sel_gap_pure']) > .25]; d['strata_selection_biased'] = biased
    if len(biased) >= 2:
        return 'alat_masih_bias_pemilihan', d
    low = [st for st, v in strata.items() if v['n_eligible'] < 10]; d['strata_low_coverage'] = low
    if len(low) >= 2:
        return 'liputan_rendah', d
    return 'alat_sah', d


def band(R, inj):
    lo, hi = (inj['mixed'] + inj['p75'])/2, (inj['p75'] + inj['pure'])/2
    return 'tiada atau lemah' if R < lo else ('separa, setara p75' if R < hi else 'seperti anchor tulen')


# ---------------------------------------------------------------- runs

def _log(name, payload, data_ref, data_desc, limits, extra_tags=None):
    mlflow.set_tracking_uri(tracking_uri()); mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=name) as run:
        tags = {'stage': 'd19b', 'training': 'none', 'semcor_read': 'false', 'pw_eval_read': 'false', 'device_class': 'cpu_gpu_simulator', **(extra_tags or {})}
        mlflow.set_tags(tags)
        log_contract(mlflow, RunContract('classical', tags['device_class'], 'D19b three-way article-split anchor-measure calibration (descriptive)',
                     'projection of cue profiles on the origin contrast; no energy model', 'token IDs', 'not applicable', 'article thirds and permutations',
                     191, data_ref, data_desc, 'no graph', limits), {'n_targets': len(payload.get('targets', []))})
        mlflow.log_dict(payload, 'results.json'); mlflow.log_artifact(str(Path(__file__)), 'source_snapshot')
        print('RUN', run.info.run_id); return run.info.run_id


def synthetic():
    from scripts import run_ising_b_purity as P
    out = {}
    for cond in P.CONDS:
        D = P.generate17(P.GENS[0], cond); ce, cu, se, dc = D['train_center'], D['train_cues'], D['train_sense'], D['train_doc']
        targets = list(range(10, 20)); splits, Mt, cand = prepare(ce, cu, dc, targets, P.N_C, P.N_Q); R = []
        for w in targets:
            i = np.flatnonzero(ce == w); R.append(score_target(Mt, cand, cu[i], se[i], dc[i], splits, P.N_Q)['R3'])
        out[cond] = {'R3_median': float(np.median([r for r in R if r is not None])), 'R3': R}
    print(json.dumps({k: v['R3_median'] for k, v in out.items()}, indent=1))
    _log('d19b-synthetic', {'synthetic': out}, 'P17 g=20261211', 'synthetic TRAIN, centers 10-19', 'V0 sanity check')
    return out


def synthetic_result(client):
    exp = client.get_experiment_by_name(EXPERIMENT)
    syn_runs = client.search_runs([exp.experiment_id], "tags.mlflow.runName = 'd19b-synthetic' and attributes.status = 'FINISHED'", order_by=['start_time DESC'])
    if not syn_runs:
        raise SystemExit('run `synthetic` first (V0)')
    return json.loads(Path(client.download_artifacts(syn_runs[0].info.run_id, 'results.json')).read_text())['synthetic']


def pw3b():
    from scripts.build_pseudoword_training_windows import V
    client = MlflowClient(tracking_uri()); syn = synthetic_result(client)
    (tc, tq, tt, to, td), targets = load_train(client)
    t0 = time.monotonic(); splits, Mt, cand = prepare(tc, tq, td, [t for t, *_ in targets], V, V)
    print('prepared', round(time.monotonic() - t0, 1), 's; candidates per split', [len(c) for c in cand][:3], flush=True)
    rows, t1 = [], time.monotonic()
    for n, tgt in enumerate(targets):
        row = target_row(Mt, cand, splits, V, tc, tq, tt, to, td, *tgt)
        rows.append(row); print(json.dumps({k: row.get(k) for k in ('target', 'stratum', 'R3', 'G3', 'n_valid', 'mixed_article_fraction', 'detected_article')}), flush=True)
        if n == 2 and (time.monotonic() - t1)/3*len(targets) > 30*60:
            raise SystemExit(f'projected {(time.monotonic() - t1)/3*len(targets)/60:.0f} min > 30 min: stop and ask (spec D19b.7)')
    summarise(rows, syn, client)


def load_train(client):
    """V3b PW-TRAIN arrays (train_* only, hashes checked) and the target list."""
    from word_energy.text8_development import sha_array
    info = json.loads(Path(client.download_artifacts(V3B_RUN, 'fixture.json')).read_text())
    with np.load(client.download_artifacts(V3B_RUN, 'dataset/pseudoword_v3b_windows.npz'), allow_pickle=False) as z:
        arrs = [z[f'train_{k}'] for k in ('center', 'cues', 'target', 'origin', 'doc')]      # eval_* never accessed
    for k, a in zip(('train_center', 'train_cues', 'train_target', 'train_origin', 'train_doc'), arrs):
        if sha_array(a) != info['hashes'][k]:
            raise ValueError(f'{k} hash mismatch')
    targets = [(p['a'], 'random', p['stratum'], p['a_word'] + '/' + p['b_word'], None) for p in info['pairs']] + \
              [(c['a'], 'control', c['stratum'], c['word'], c['p']) for c in info['controls']]
    return arrs, targets


def target_row(Mt, cand, splits, V, tc, tq, tt, to, td, t, kind, stratum, label, p0):
    """Everything D19b computes for one target (seeds keyed by the target id, so order and parallelism do not matter)."""
    i = np.flatnonzero((tc == t) & (tt == t)); wq, wo, wd = tq[i], to[i], td[i]
    real = score_target(Mt, cand, wq, wo, wd, splits, V)
    row = {'target': label, 'id': int(t), 'kind': kind, 'stratum': stratum, 'n': [int((wo == 0).sum()), int((wo == 1).sum())], **real,
           **detection(Mt, cand, wq, wo, wd, splits, V, real['G3'], (int(t),))}
    if kind == 'random':
        irng = np.random.default_rng(np.random.SeedSequence([191, 1, int(t)]))
        row['inject'] = {k: score_target(Mt, cand, wq, wo, wd, splits, V, irng, k) for k in INJ}
    else:
        lab = article_clustered_labels(wd, p0, np.random.default_rng(np.random.SeedSequence([191, 2, int(t)])))
        cr = score_target(Mt, cand, wq, lab, wd, splits, V)
        row['clustered'] = {**cr, **detection(Mt, cand, wq, lab, wd, splits, V, cr['G3'], (int(t), 1))}
    return row


def summarise(rows, syn, client, extra_tags=None):
    med = lambda x: float(np.median(x)) if len(x) else None
    strata = {}
    for st in ('50:50', '70:30', '90:10'):
        rs = [r for r in rows if r['kind'] == 'random' and r['stratum'] == st]; el = [r for r in rs if r['eligible']]
        inj = {k: med([r['inject'][k]['inj_scale'] for r in rs if r['inject'][k]['inj_scale'] is not None]) for k in INJ}
        gaps = [r['inject']['pure']['inj_scale_picked'] - r['inject']['pure']['inj_scale_unpicked'] for r in rs
                if r['inject']['pure']['inj_scale_picked'] is not None and r['inject']['pure']['inj_scale_unpicked'] is not None]
        inf = [r for r in el if r['informative']]
        strata[st] = {'n': len(rs), 'n_eligible': len(el), 'R3_median': med([r['R3'] for r in el]), 'inj': inj, 'sel_gap_pure': med(gaps),
                      'inj_recovered': {k: med([r['inject'][k]['inj_recovered'] for r in rs if r['inject'][k]['inj_recovered'] is not None]) for k in INJ},
                      'inj_pairR': {k: med([r['inject'][k]['inj_pairR'] for r in rs if r['inject'][k]['inj_pairR'] is not None]) for k in INJ},
                      'inj_coverage': {k: int(sum(r['inject'][k]['inj_scale'] is not None for r in rs)) for k in INJ},
                      'n_null_informative': len(inf), 'detected_article': int(sum(r['detected_article'] for r in inf)),
                      'detected_window': int(sum(r['detected_window'] for r in el))}
    ctrl = [r for r in rows if r['kind'] == 'control']
    controls = {'plain': ctrl, 'clustered': [r['clustered'] for r in ctrl]}
    reading, gd = gate_rule({'pure': syn['pure']['R3_median'], 'mixed': syn['mixed']['R3_median']}, strata, controls)
    summary = {'reading_gate': reading, 'gate_detail': gd, 'synthetic': {k: v['R3_median'] for k, v in syn.items()}, 'strata': strata,
               'controls_window_null': {'plain': int(sum(r['detected_window'] for r in ctrl)), 'clustered': int(sum(r['clustered']['detected_window'] for r in ctrl)), 'n': len(ctrl)}}
    if reading in ('alat_sah', 'liputan_rendah'):
        summary['bands'] = {st: band(v['R3_median'], v['inj']) for st, v in strata.items()
                            if v['R3_median'] is not None and (reading == 'alat_sah' or v['n_eligible'] >= 10) and None not in v['inj'].values()}
        r4 = client.get_run(R4_RUN); per = {p['target']: p for p in json.loads(Path(client.download_artifacts(R4_RUN, 'results.json')).read_text())['per_target'] if p.get('included')}
        pairs = [(r['R3'], per[r['target']]['auc_IB2s_bal'] - per[r['target']]['auc_B2_bal']) for r in rows
                 if r['kind'] == 'random' and r['eligible'] and r['target'] in per]
        if len(pairs) >= 3:
            from scipy.stats import spearmanr
            a = np.array(pairs); summary['r4_exploratory'] = {'n': len(a), 'source_run': r4.info.run_id, 'label': 'dilihat post hoc pada sasaran yang sama; bukan ujian',
                                                              'spearman_R3_vs_IB2s_minus_B2': float(spearmanr(a[:, 0], a[:, 1])[0])}
    print(json.dumps(summary, indent=1))
    _log('d19b-pw3b', {'summary': summary, 'targets': rows}, V3B_RUN,
         'full PW-TRAIN pool (549,911 windows, 270 articles); train_* keys only; PW-EVAL, holdout and SemCor untouched',
         'calibration study; descriptive; R4 link exploratory (targets already seen post hoc)', extra_tags)


if __name__ == '__main__':
    {'synthetic': synthetic, 'pw3b': pw3b}[sys.argv[1]]()
