"""POST HOC diagnostic (not preregistered): selector prior skew sigma(pi) of logged R4 checkpoints per pseudoword target vs true training prevalence.
Reads only logged model parameters (hash-checked) and logged R4/V3b metadata; no PW-EVAL, PW-TRAIN windows, SemCor or holdout. Output JSON to argv[1]."""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path.cwd(); sys.path.insert(0, str(ROOT))
from mlflow.tracking import MlflowClient
from word_energy.tracking import tracking_uri, sha256_file
from scripts.audit_text8_canonical_evaluator import artifact_dir
from scipy.stats import spearmanr
c = MlflowClient(tracking_uri())
r4 = json.loads(Path(c.download_artifacts('480712b031e54215bdc4f35ef5ac3bce', 'results.json')).read_text())
info = json.loads(Path(c.download_artifacts('de1e071003594d52a4f055e71a885cfd', 'fixture.json')).read_text())
ids = {p['a_word'] + '/' + p['b_word']: (p['a'], p['r_train']) for p in info['pairs']}
ids.update({x['word']: (x['a'], x['p']) for x in info['controls']})
sig = lambda x: 1/(1 + np.exp(-x))
out = {}
for arm in ('IB2s', 'IB2d0', 'R0', 'M0'):
    P = []
    for s in (17, 29, 43):
        rid = r4['checkpoints'][f'{arm}:{s}']; root = artifact_dir(c, rid); res = json.loads((root/'results.json').read_text()); cp = root/'results/checkpoint.npz'
        assert sha256_file(cp) == res['checkpoint_sha256']
        with np.load(cp) as z:
            P.append({k: z[k] for k in ('pi', 'kappa')})
    out[arm] = P
rows = []
for t in r4['per_target']:
    if not t.get('included'): continue
    a, rtrue = ids[t['target']]; maj = max(rtrue, 1 - rtrue)
    row = {'target': t['target'], 'kind': t['kind'], 'stratum': t['stratum'], 'true_major': maj}
    for arm, P in out.items():
        m = [max(sig(p['pi'][a]), 1 - sig(p['pi'][a])) for p in P]
        row[f'{arm}_prior_major'] = float(np.mean(m)); row[f'{arm}_excess'] = float(np.mean(m) - maj)
        row[f'{arm}_kappa'] = float(np.mean([np.linalg.norm(p['kappa'][a]) for p in P]))
        row[f'{arm}_auc'] = t.get(f'auc_{arm}_bal')
    rows.append(row)
summ = {}
for st in ('50:50', '70:30', '90:10'):
    rs = [r for r in rows if r['kind'] == 'random' and r['stratum'] == st]
    summ[st] = {'n': len(rs), 'true_major_med': float(np.median([r['true_major'] for r in rs])),
                **{f'{arm}_prior_major_med': float(np.median([r[f'{arm}_prior_major'] for r in rs])) for arm in out},
                **{f'{arm}_excess_med': float(np.median([r[f'{arm}_excess'] for r in rs])) for arm in out},
                **{f'{arm}_frac_excess_gt_.2': float(np.mean([r[f'{arm}_excess'] > .2 for r in rs])) for arm in out}}
rand = [r for r in rows if r['kind'] == 'random']
for arm in ('IB2s', 'IB2d0'):
    summ[f'spearman_excess_vs_auc_{arm}'] = float(spearmanr([r[f'{arm}_excess'] for r in rand], [r[f'{arm}_auc'] for r in rand])[0])
allpi = {arm: float(np.median([np.median(np.abs(sig(p['pi']) - .5)) for p in P])) for arm, P in out.items()}
summ['all_centers_median_abs_sigma_minus_half'] = allpi
summ['controls'] = [{k: r[k] for k in ('target', 'true_major', 'IB2s_prior_major', 'IB2d0_prior_major')} for r in rows if r['kind'] == 'control']
json.dump({'summary': summ, 'rows': rows}, open(sys.argv[1], 'w'), indent=1)
print(json.dumps(summ, indent=1))
