"""POST HOC (critic D19, not preregistered): decompose the D19 score on PW-TRAIN only.

Reuses the frozen D19 functions (scripts/measure_anchor_contrast.py, commit dbebed8) on the first N_SPLITS_PH article
splits (same SeedSequence([19, s]) seeds). Reads only train_* keys of the V3b npz (hashes checked); eval_* never read.
No SemCor, holdout or PW-EVAL. Per target and direction it records:
  den_B         <(B0-B1)/2, d_A>   (denominator of r^B)
  dd_A          <d_A, d_A>/2       (the same quantity if d_A had no sampling noise relative to B)
  c0, c1        selected candidate ids (= frequency rank in the V3b vocabulary) and their r^B
  rB_dB         r^B of the same selected candidates with the direction re-estimated on B (d_B): selection on A no
                longer shares the noise of the evaluation direction (leak-free variant of R)
  rB_all_med    median |r^B| over ALL candidates (scale of "unrelated" words)
  R3            three-way variant: half A split again by article (SeedSequence([19, 100+s])) into A1/A2; candidates
                selected on A1 (direction d_A1), evaluated on B with direction d_A2 (num <P_c^B - m^B, d_A2>, den
                <(B0-B1)/2, d_A2>). Selection noise, direction noise and evaluation profiles are mutually independent.
Plus full-pool ||P0 - P1||_2 per target. Output: JSON to argv[1].
"""
from pathlib import Path
import json, sys
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import measure_anchor_contrast as M
from word_energy.text8_development import sha_array

N_SPLITS_PH = 5
ART = ROOT/'mlruns'


def main(out):
    v3 = next(ART.glob(f'*/{M.V3B_RUN}/artifacts'))
    info = json.loads((v3/'fixture.json').read_text())
    with np.load(v3/'dataset/pseudoword_v3b_windows.npz', allow_pickle=False) as z:
        tc, tq, tt, to, td = (z[f'train_{k}'] for k in ('center', 'cues', 'target', 'origin', 'doc'))   # eval_* never accessed
    for k, a in (('train_center', tc), ('train_cues', tq), ('train_target', tt), ('train_origin', to), ('train_doc', td)):
        assert sha_array(a) == info['hashes'][k], k
    words = json.loads(next(ART.glob('*/3387fc4fb99646f1b7aacd518f39bf10/artifacts'))
                       .joinpath('config.json').read_text(encoding='utf8'))['vocabulary']
    V = len(words)
    targets = [(p['a'], 'random', p['stratum'], p['a_word'] + '/' + p['b_word']) for p in info['pairs']] + \
              [(c['a'], 'control', c['stratum'], c['word']) for c in info['controls']]
    orig = M.article_splits; M.article_splits = lambda docs, n=N_SPLITS_PH: orig(docs, n)   # first 5 frozen seeds only
    splits = M.article_splits(td)
    _, Mh, cand_h = M.prepare(tc, tq, td, [t for t, *_ in targets], V, V)
    Mh, cand_h = Mh[:N_SPLITS_PH], cand_h[:N_SPLITS_PH]
    quarters = []
    for s_, halves in enumerate(splits):
        qs = []
        for h in halves:
            hs = sorted(h); rng = np.random.default_rng(np.random.SeedSequence([19, 100 + s_])); perm = rng.permutation(hs)
            h1 = set(perm[:len(hs)//2].tolist()); h2 = set(perm[len(hs)//2:].tolist())
            C = M.center_counts(tc, tq, np.flatnonzero(np.isin(td, list(h1))), V, V)[cand_h[s_]]
            qs.append((h1, h2, C/np.maximum(C.sum(1, keepdims=True), 1)))
        quarters.append(qs)
    rows = []
    for t, kind, stratum, label in targets:
        i = np.flatnonzero((tc == t) & (tt == t)); wq, wo, wd = tq[i], to[i], td[i]
        full = [M.prof(M.counts(wq[wo == o], V)) for o in (0, 1)]
        dirs = []
        for s, halves in enumerate(splits):
            sel = [np.isin(wd, list(h)) for h in halves]
            for a, b in ((0, 1), (1, 0)):
                A0, A1 = (M.prof(M.counts(wq[sel[a] & (wo == o)], V)) for o in (0, 1))
                B0, B1 = (M.prof(M.counts(wq[sel[b] & (wo == o)], V)) for o in (0, 1))
                dA, dB = A0 - A1, B0 - B1
                rA, _ = M.r_scores(Mh[s][a], A0, A1, dA); c0, c1 = int(np.nanargmax(rA)), int(np.nanargmin(rA))
                rB, _ = M.r_scores(Mh[s][b], B0, B1, dA); rBB, _ = M.r_scores(Mh[s][b], B0, B1, dB)
                ids = cand_h[s]
                h1, h2, PcA1 = quarters[s][a]; s1, s2 = np.isin(wd, list(h1)), np.isin(wd, list(h2))
                Q10, Q11 = (M.prof(M.counts(wq[s1 & (wo == o)], V)) for o in (0, 1)); Q20, Q21 = (M.prof(M.counts(wq[s2 & (wo == o)], V)) for o in (0, 1))
                r1, _ = M.r_scores(PcA1, Q10, Q11, Q10 - Q11); k0, k1 = int(np.nanargmax(r1)), int(np.nanargmin(r1))
                r3, _ = M.r_scores(Mh[s][b], B0, B1, Q20 - Q21)
                dirs.append({'den_B': float(((B0 - B1)/2)@dA), 'dd_A': float(dA@dA/2), 'nA': [int((sel[a] & (wo == o)).sum()) for o in (0, 1)],
                             'nB': [int((sel[b] & (wo == o)).sum()) for o in (0, 1)],
                             'c0': int(ids[c0]), 'c1': int(ids[c1]), 'rA': [float(rA[c0]), float(rA[c1])], 'rB': [float(rB[c0]), float(rB[c1])],
                             'rB_dB': [float(rBB[c0]), float(rBB[c1])], 'rB_all_med': float(np.nanmedian(np.abs(rB))),
                             'R3': float(.5*(r3[k0] - r3[k1])), 'R3_c': [int(ids[k0]), int(ids[k1])]})
        rows.append({'target': label, 'kind': kind, 'stratum': stratum, 'id': int(t), 'norm_d_full': float(np.linalg.norm(full[0] - full[1])),
                     'dirs': dirs})
        print(label, flush=True)
    Path(out).write_text(json.dumps({'n_splits': N_SPLITS_PH, 'n_candidates': [len(c) for c in cand_h], 'words_top': words[:200],
                                     'words_selected': {str(k): words[k] for k in {d[c] for r in rows for d in r['dirs'] for c in ('c0', 'c1')} | {d['R3_c'][j] for r in rows for d in r['dirs'] for j in (0, 1)}},
                                     'rows': rows}))


if __name__ == '__main__':
    main(sys.argv[1])
