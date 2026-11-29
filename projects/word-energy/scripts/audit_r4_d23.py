"""Diagnostik D23 (spec frozen in commit 238d8b5): exploratory descriptive audit of R4 from logged artifacts only.

Reads results.json of R4 (480712b0...) and P22 (32015e24...) and V3b fixture.json; never an .npz, split, SemCor or holdout.
Usage (project root, .venv python):  audit_r4_d23.py run
"""
from pathlib import Path
import json, math, sys
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))

R4_RUN = '480712b031e54215bdc4f35ef5ac3bce'; P22_RUN = '32015e24142f4d56adb0390d7b992f07'; V3B_RUN = 'de1e071003594d52a4f055e71a885cfd'
SCORERS = ('B2', 'IB2s', 'IB2d0', 'M0', 'R0', 'IB2w'); PAIRS = (('IB2s', 'B2'), ('IB2d0', 'B2'), ('M0', 'B2'), ('IB2s', 'M0'), ('IB2w', 'IB2s'))
EXPERIMENT = 'word-energy-sense-mechanism-gate'


def variance_split(T):
    """Two-way decomposition without replication of a (targets x scorers) table: sums of squares for target, scorer, residual."""
    T = np.asarray(T, float); g = T.mean(); n_t, n_s = T.shape
    ss_t = n_s*((T.mean(1) - g)**2).sum(); ss_s = n_t*((T.mean(0) - g)**2).sum(); ss_tot = ((T - g)**2).sum()
    return {'ss_target': float(ss_t), 'ss_scorer': float(ss_s), 'ss_residual': float(ss_tot - ss_t - ss_s), 'ss_total': float(ss_tot),
            'scorer_over_target': float(ss_s/ss_t) if ss_t > 0 else None}


def sign_test(d):
    """Exact two-sided sign test (zeros dropped)."""
    d = np.asarray(d, float); pos, neg = int((d > 0).sum()), int((d < 0).sum()); n = pos + neg
    if n == 0:
        return {'pos': 0, 'neg': 0, 'p_two_sided': 1.0}
    k = min(pos, neg); p = min(1.0, 2*sum(math.comb(n, i) for i in range(k + 1))/2**n)
    return {'pos': pos, 'neg': neg, 'p_two_sided': float(p)}


def concentration(auc, k=5):
    ex = np.clip(np.asarray(auc, float) - .5, 0, None); tot = ex.sum()
    top = np.argsort(-np.asarray(auc, float))[:k]
    return {'top_share': float(ex[top].sum()/tot) if tot > 0 else None, 'n_gt_.6': int((np.asarray(auc) > .6).sum()), 'top_idx': sorted(int(i) for i in top)}


def jaccard(a, b):
    a, b = set(a), set(b); return len(a & b)/len(a | b) if a | b else None


def readings(median_rho, scorer_over_target, n_big_diff, p_sign):
    shared = median_rho >= .70 and scorer_over_target is not None and scorer_over_target < .10
    specific = n_big_diff >= 5 and p_sign < .10
    out = []
    if shared:
        out.append('isyarat sebahagian besarnya dikongsi')
    if specific:
        out.append('perbezaan khusus model wujud')
    return out or ['bercampur atau tidak tentu']


def spearman_matrix(cols):
    from scipy.stats import spearmanr
    names = list(cols); M = {a: {b: float(spearmanr(cols[a], cols[b])[0]) for b in names} for a in names}
    off = [M[a][b] for i, a in enumerate(names) for b in names[i + 1:]]
    return M, float(np.median(off))


def analyse(r4, p22, fixture):
    w = {p['target']: p for p in p22['per_target'] if p.get('included')}
    rtrue = {p['a_word'] + '/' + p['b_word']: p['r_train'] for p in fixture['pairs']}
    rows = []
    for p in r4['per_target']:
        if not p.get('included') or p['kind'] != 'random':
            continue
        q = w[p['target']]; row = {'target': p['target'], 'stratum': p['stratum'], 'support_min': min(p['support']), 'r_train': rtrue[p['target']]}
        for s in SCORERS:
            src, key = (q, 'IB2w') if s == 'IB2w' else (p, s)
            for ty in ('bal', 'aa', 'bb'):
                row[f'{s}_{ty}'] = src[f'auc_{key}_{ty}']; row[f'{s}_{ty}_seeds'] = src[f'auc_{key}_{ty}_by_seed']
        rows.append(row)
    r50 = [r for r in rows if r['stratum'] == '50:50']; out = {'n_random': len(rows), 'n_50': len(r50)}
    from scipy.stats import spearmanr
    out['Q1_50'], out['Q1_50_median'] = spearman_matrix({s: [r[f'{s}_bal'] for r in r50] for s in SCORERS})
    out['Q1_all'], out['Q1_all_median'] = spearman_matrix({s: [r[f'{s}_bal'] for r in rows] for s in SCORERS})
    T = np.array([[r[f'{s}_bal'] for s in SCORERS] for r in r50])
    out['Q2'] = variance_split(T)
    out['Q2']['mean_within_cell_seed_var'] = float(np.mean([np.var(r[f'{s}_bal_seeds'], ddof=1) for r in r50 for s in SCORERS]))
    out['Q2']['between_target_var_per_scorer'] = {s: float(np.var([r[f'{s}_bal'] for r in r50], ddof=1)) for s in SCORERS}
    q3 = {}
    for a, b in PAIRS:
        d = np.array([r[f'{a}_bal'] - r[f'{b}_bal'] for r in r50])
        q3[f'{a}-{b}'] = {'median': float(np.median(d)), 'min': float(d.min()), 'max': float(d.max()), 'n_abs_gt_.03': int((np.abs(d) > .03).sum()), **sign_test(d)}
    out['Q3_50'] = q3
    conc = {s: concentration([r[f'{s}_bal'] for r in r50]) for s in SCORERS}
    out['Q4_50'] = {s: {k: v for k, v in c.items() if k != 'top_idx'} | {'top5': [r50[i]['target'] for i in c['top_idx']]} for s, c in conc.items()}
    out['Q4_50_jaccard_top5'] = {f'{a}|{b}': jaccard(conc[a]['top_idx'], conc[b]['top_idx']) for i, a in enumerate(SCORERS) for b in SCORERS[i + 1:]}
    out['Q5_all'] = {s: {'rho_log_support': float(spearmanr([r[f'{s}_bal'] for r in rows], [math.log(r['support_min']) for r in rows])[0]),
                         'rho_imbalance': float(spearmanr([r[f'{s}_bal'] for r in rows], [abs(r['r_train'] - .5) for r in rows])[0])} for s in SCORERS}
    out['Q6_50'] = {s: {'median_aa_minus_bb': float(np.median([r[f'{s}_aa'] - r[f'{s}_bb'] for r in r50])),
                        'n_aa_minus_bb_gt_.05': int(sum(r[f'{s}_aa'] - r[f'{s}_bb'] > .05 for r in r50))} for s in SCORERS}
    out['readings'] = readings(out['Q1_50_median'], out['Q2']['scorer_over_target'], q3['IB2s-B2']['n_abs_gt_.03'], q3['IB2s-B2']['p_two_sided'])
    return out, rows


def main():
    import mlflow
    from mlflow.tracking import MlflowClient
    from word_energy.tracking import RunContract, log_contract, tracking_uri
    client = MlflowClient(tracking_uri()); rd = lambda run, f: json.loads(Path(client.download_artifacts(run, f)).read_text())
    out, rows = analyse(rd(R4_RUN, 'results.json'), rd(P22_RUN, 'results.json'), rd(V3B_RUN, 'fixture.json'))
    mlflow.set_tracking_uri(tracking_uri()); mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name='d23-r4-audit') as run:
        mlflow.set_tags({'stage': 'd23', 'posthoc': 'true', 'exploratory': 'true', 'training': 'none', 'semcor_read': 'false', 'pw_eval_read': 'false',
                         'device_class': 'cpu_gpu_simulator', 'reading': '; '.join(out['readings'])})
        log_contract(mlflow, RunContract('classical', 'cpu_gpu_simulator', 'D23 exploratory descriptive audit of logged R4 metrics', 'AUC_bal/aa/bb per target (logged)',
                     'not applicable', 'not applicable', 'none', 0, f'{R4_RUN},{P22_RUN}', 'logged per-target metrics only; no split read',
                     'no graph', 'exploratory; R4 results already seen; no causal identification'), {'readings': out['readings']})
        mlflow.log_dict({'analysis': out, 'rows': rows}, 'results.json'); mlflow.log_artifact(str(Path(__file__)), 'source_snapshot')
        print('RUN', run.info.run_id)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    if sys.argv[1:] == ['run']:
        main()
