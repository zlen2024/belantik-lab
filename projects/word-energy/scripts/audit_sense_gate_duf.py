"""Pindaan 8 part A1: frequency predictions of Du-f (alpha = 1) against Du (alpha = .25). No training here.

Frozen spec (committed before the Du-f / V1u-f runs):
  models   : latest FINISHED stage2-{Du,Duf,V1u,V1uf}-seed{17,29,43} on data run 3ee7af80e7734913a622d451a349a6c0.
  measures : exactly those of audit_sense_gate_measurement.py (L_real, L_avg, L_prior, W, P, bias slope, W per TRAIN
             frequency quintile, L_real - L_uni), with each model's OWN prior alpha*log(pool_count+1).
  bootstrap: GATE articles, 1,000 replicates, seed 20261124, three seeds averaged per replicate, for W, P,
             L_real - L_uni of every arm and for the paired contrasts Duf - Du and V1uf - V1u (W, L_real).
  predictions (Lean L1: free-score frequency share 1 - alpha):
    P1 slope : Duf bias slope vs log(TRAIN count + 1) lies in [-.25, .25] in >= 2/3 seeds (Du: .68-.77).
    P2 W     : lower 95% bound of GATE W(Duf) - W(Du) > 0.
    P3       : descriptive; W per quintile for Duf (prediction from R4a: if rare-word W < 0 is capacity
               overfitting, it persists with the full prior).
    P4       : descriptive; GATE L_real(Duf) - L_uni (TRAIN-only add-one unigram); V1uf - V1u contrasts.
  F_pass = P1 and P2. Pindaan 7 gates of the Duf runs are reported descriptively (G2 is not a sense measure).
No SemCor or holdout article is read. CPU classical exact enumeration; no THRML, Torx or hardware.
"""
from pathlib import Path
import json, sys, time
import mlflow, numpy as np
from mlflow.tracking import MlflowClient
from scipy.special import expit, logsumexp, softmax
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts.audit_sense_gate_measurement import DATA_RUN, N_BOOT, SEED, V, ce_rows, donors, ising_fields, latest, lnorm, slope, vector_ctx
from scripts.audit_text8_canonical_evaluator import artifact_dir
from word_energy.sense_gate_training import SEEDS
from word_energy.star_posterior import unary_logits
from word_energy.tracking import RunContract, log_contract, tracking_uri

ARMS = {'Du': .25, 'Duf': 1.0, 'V1u': .25, 'V1uf': 1.0}; SLOPE_BAND = .25


def model_rows(p, arm, alpha, pool, splits, donor, tcount):
    prior = alpha*np.log(pool + 1.0); rec = {}; rows = {}
    if arm.startswith('Du'):
        lq_ctr = lnorm(unary_logits(p['biases'], p['internal'])); lq_cue = lnorm(unary_logits(p['cue_biases'], p['cue_internal']))
        g = 6.0*expit(float(p['strength']))*softmax(p['interaction']); rec['lambda'] = float(g.sum()); qT = np.exp(lq_ctr).T
        feat = lambda qq, kk: ising_fields(lq_cue, g, qq, kk)

        def score(f):
            fm = f.max(1, keepdims=True); return prior[None] + np.log(np.exp(f - fm)@qT) + fm
        fbar = feat(splits['train'][1], splits['train'][2]).mean(0); bias = logsumexp(lq_ctr + fbar[None], axis=1)
    else:
        emb, cemb, sc6 = p['emb'], p['ctx_emb'], 6.0*expit(float(p['scale']))
        feat = lambda qq, kk: vector_ctx(cemb, qq, kk)

        def score(x):
            return prior[None] + sc6*x@emb[:V].T
        fbar = feat(splits['train'][1], splits['train'][2]).mean(0); bias = sc6*emb[:V]@fbar
    rec['bias_slope_vs_log_train_count'] = slope(bias, np.log(tcount + 1)); rec['bias_slope_vs_log_pool_count'] = slope(bias, np.log(pool + 1))
    for name, (c, q, k) in splits.items():
        f = feat(q, k); real = ce_rows(score, f, c); avg = ce_rows(score, np.broadcast_to(fbar, f.shape), c)
        zero = ce_rows(score, np.zeros_like(f), c); ok = donor[name] >= 0
        swap = np.full(len(c), np.nan); swap[ok] = ce_rows(score, f[donor[name][ok]], c[ok])
        rows[name] = {'real': real, 'avg': avg, 'swap': swap}
        rec[name] = {'L_real': float(real.mean()), 'L_avg': float(avg.mean()), 'L_prior': float(zero.mean()), 'W': float((avg - real).mean()),
                     'P': float(np.nanmean(swap - real))}
    return rec, rows


def main():
    start = time.monotonic(); mlflow.set_tracking_uri(tracking_uri()); client = MlflowClient()
    exp = client.get_experiment_by_name('word-energy-sense-mechanism-gate')
    with np.load(artifact_dir(client, DATA_RUN)/'dataset/windows.npz', allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    pool = data['pool_center_counts'].astype(float); tcount = np.bincount(data['train_center'], minlength=V).astype(float)
    log_uni = np.log(tcount + 1) - np.log((tcount + 1).sum()); ranks = np.argsort(np.argsort(tcount)); fdec = (ranks*10)//V; fquin = (ranks*5)//V
    splits = {n: (data[f'{n}_center'], data[f'{n}_cues'], data[f'{n}_k']) for n in ('train', 'gate')}
    rng = np.random.default_rng(SEED); donor = {n: donors(c, k, fdec, rng) for n, (c, q, k) in splits.items()}
    gc = splits['gate'][0]; models = {}; rows = {}
    for arm, alpha in ARMS.items():
        for seed in SEEDS:
            rid, p = latest(client, exp, f'stage2-{arm}-seed{seed}'); rec, r = model_rows(p, arm, alpha, pool, splits, donor, tcount)
            rec['run_id'] = rid; rec['prior_alpha'] = alpha
            rec['gate']['L_real_minus_L_uni'] = float(r['gate']['real'].mean() + log_uni[gc].mean())
            rec['gate_W_by_train_freq_quintile'] = [float((r['gate']['avg'] - r['gate']['real'])[fquin[gc] == b].mean()) for b in range(5)]
            if arm == 'Duf':
                res = json.loads((artifact_dir(client, rid)/'results.json').read_text()); rec['pindaan7_gates_descriptive'] = res.get('gates')
            models[f'{arm}:{seed}'] = rec; rows[f'{arm}:{seed}'] = r['gate']
            print(arm, seed, json.dumps({'slope': rec['bias_slope_vs_log_train_count'], 'gate': rec['gate']}), flush=True)
    doc = data['gate_doc']; docs = np.unique(doc); bydoc = [np.flatnonzero(doc == d) for d in docs]; luni = -log_uni[gc]
    brng = np.random.default_rng(SEED); boot = {}
    def add(k, v):
        boot.setdefault(k, []).append(float(v))
    for _ in range(N_BOOT):
        idx = np.concatenate([bydoc[i] for i in brng.integers(len(docs), size=len(docs))]); m = {}
        for arm in ARMS:
            rs = [rows[f'{arm}:{s}'] for s in SEEDS]
            m[arm] = {'W': np.mean([(r['avg'][idx] - r['real'][idx]).mean() for r in rs]), 'P': np.mean([np.nanmean(r['swap'][idx] - r['real'][idx]) for r in rs]),
                      'L_real': np.mean([r['real'][idx].mean() for r in rs])}
            add(f'{arm}:W', m[arm]['W']); add(f'{arm}:P', m[arm]['P']); add(f'{arm}:L_real_minus_L_uni', m[arm]['L_real'] - luni[idx].mean())
        for a, b in (('Duf', 'Du'), ('V1uf', 'V1u')):
            add(f'{a}-{b}:W', m[a]['W'] - m[b]['W']); add(f'{a}-{b}:L_real', m[a]['L_real'] - m[b]['L_real'])
    gb = {k: {'mean': float(np.mean(v)), 'ci95': np.quantile(v, [.025, .975]).tolist()} for k, v in boot.items()}
    slopes = [models[f'Duf:{s}']['bias_slope_vs_log_train_count']['slope'] for s in SEEDS]
    pred = {'P1_slope_in_band_seeds': int(sum(abs(x) <= SLOPE_BAND for x in slopes)), 'P1_slopes': slopes,
            'P2_W_Duf_minus_Du_ci95': gb['Duf-Du:W']['ci95']}
    pred['P1_pass'] = pred['P1_slope_in_band_seeds'] >= 2; pred['P2_pass'] = gb['Duf-Du:W']['ci95'][0] > 0; pred['F_pass'] = pred['P1_pass'] and pred['P2_pass']
    summary = {'predictions': pred, 'gate_bootstrap': gb, 'models': models, 'L_uni_addone_gate': float(luni.mean()), 'elapsed_seconds': time.monotonic() - start,
               'limits': 'prior uses pool counts incl. GATE (as Du, for a one-variable contrast); GATE is development data; three seeds; CPU classical'}
    mlflow.set_experiment('word-energy-sense-mechanism-gate')
    with mlflow.start_run(run_name='duf-a1-frequency-audit') as run:
        mlflow.set_tags({'stage': 'pindaan8', 'semcor_read': 'false', 'training': 'none'})
        log_contract(mlflow, RunContract('classical', 'cpu_gpu_simulator', 'Pindaan 8 A1 audit: Du vs Duf (Ising6 star), V1u vs V1uf (vector)',
                     'O1 score = alpha log(pool+1) + log sum_s q_w(s) prod_c m_c(s) (Ising) or + s e_w.ctx (vector); CE in nats',
                     'spins {-1,+1} / vectors', 'beta=1 absorbed', 'exact enumeration of 64 states, no sampler', SEED, DATA_RUN,
                     'stage2 TRAIN 200k / GATE 20k fit windows; holdout and SemCor untouched', 'star 1 center + 2-4 leaves', summary['limits']),
                     {'predictions': pred})
        mlflow.log_dict(summary, 'results.json'); mlflow.log_artifact(str(Path(__file__)), 'source_snapshot')
        print('RUN', run.info.run_id); print(json.dumps({'predictions': pred, 'gate_bootstrap': gb}, indent=1))


if __name__ == '__main__':
    main()
