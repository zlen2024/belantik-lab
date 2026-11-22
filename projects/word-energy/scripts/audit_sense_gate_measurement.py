"""R4a measurement audit on EXISTING checkpoints (RESEARCH_SUPPORT_PLAN.md §3, §7.2, §7.4 step 2). No training.

Frozen spec (committed before the first run):
  models   : stage2-Du-seed{17,29,43} (Ising6 star, untied) and stage2-V1u-seed{17,29,43} (vector, untied), the
             latest FINISHED run of each name; data run 3ee7af80e7734913a622d451a349a6c0 (TRAIN 200k / GATE 20k).
  scoring  : exact O1 cross-entropy over all 2,000 centers, nats per window, model's own frozen prior
             0.25*log(pool_count+1) (pool counts include GATE windows: known leak, reported, not changed here).
  L_uni    : add-one unigram from TRAIN centers only, normalised over 2,000 candidates (also the unsmoothed TRAIN
             empirical entropy for continuity with the Du critic).
  L_prior  : g = 0 (Ising) / dot product off (vector).
  L_avg    : one fixed field per model = mean over ALL TRAIN windows of the combined log-message per state
             f_x(s) = sum_c log m_c(s) (Ising, before logsumexp) / mean TRAIN context vector (vector).
  L_real   : native cues.            W = L_avg - L_real (window-specific gain).
  L_swap   : the whole cue set replaced by the cue set of a donor window from the SAME split, same k, same
             TRAIN-frequency decile of the center, different center; donor drawn uniformly, seed 20261124.
             Windows without a donor are excluded from P (coverage reported). P = L_swap - L_real on the same subset.
  slope    : bias b_w = logsumexp_s(log q_w(s) + fbar(s)) (Ising) / 6 sigmoid(a) cbar.e_w (vector), regressed on
             log(TRAIN count + 1) and on log(pool count + 1) over all 2,000 words; slope and Pearson r.
             Theory (Lean L1, free scores): slope ~ 1 - 0.25 = 0.75 for these checkpoints.
  inference: GATE article bootstrap, 1,000 replicates, seed 20261124; in each replicate the per-seed means are
             averaged over the three seeds; 95% percentile interval. Describes article variation in the fit pool
             with three fixed seeds; not a new-article estimate.
  Also: W per TRAIN-frequency quintile of the center (GATE), per-seed TRAIN and GATE values.
No SemCor or holdout article is read. CPU classical; no THRML, Torx or hardware.
"""
from pathlib import Path
import json, sys, time
import mlflow, numpy as np
from mlflow.tracking import MlflowClient
from scipy.special import expit, logsumexp, softmax
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts.audit_text8_canonical_evaluator import artifact_dir
from word_energy.sense_gate_training import SEEDS
from word_energy.star_posterior import states, unary_logits
from word_energy.tracking import RunContract, log_contract, sha256_file, tracking_uri

DATA_RUN = '3ee7af80e7734913a622d451a349a6c0'; SEED = 20261124; N_BOOT = 1000; V = 2000; D = 6
S = states(D)


def latest(client, exp, name):
    run = client.search_runs([exp.experiment_id], f"tags.mlflow.runName = '{name}' and attributes.status = 'FINISHED'",
                             order_by=['start_time DESC'])[0]
    root = artifact_dir(client, run.info.run_id); res = json.loads((root/'results.json').read_text())
    cp = root/'results/checkpoint.npz'; assert sha256_file(cp) == res['checkpoint_sha256']
    with np.load(cp, allow_pickle=False) as z:
        return run.info.run_id, {k: z[k] for k in z.files}


def lnorm(L):
    return L - logsumexp(L, axis=1, keepdims=True)


def ising_fields(lq_cue, g, cues, k):
    f = np.zeros((len(cues), 1 << D))
    for kk in (2, 3, 4):
        LM = logsumexp(lq_cue[:, None, :] + ((S*(g/kk))@S.T)[None], axis=2)
        rows = np.flatnonzero(k == kk)
        for col in range(4):
            cc = cues[rows, col]; m = cc >= 0
            f[rows[m]] += LM[cc[m]]
    return f


def vector_ctx(emb, cues, k):
    return np.sum(emb[np.maximum(cues, 0)]*(cues >= 0)[..., None], axis=1)/k[:, None]


def ce_rows(score_fn, feats, center, B=8000):
    """Per-window cross-entropy over all V centers."""
    out = np.empty(len(center))
    for a in range(0, len(center), B):
        sc = score_fn(feats[a:a+B]); out[a:a+B] = logsumexp(sc, 1) - sc[np.arange(len(sc)), center[a:a+B]]
    return out


def donors(center, k, fbin, rng):
    """For each window, a donor index with same k and center-frequency bin but a different center (or -1)."""
    out = np.full(len(center), -1)
    for kk in np.unique(k):
        for b in np.unique(fbin):
            idx = np.flatnonzero((k == kk) & (fbin[center] == b))
            if len(idx) < 2:
                continue
            for i in idx:
                for _ in range(20):
                    j = idx[rng.integers(len(idx))]
                    if center[j] != center[i]:
                        out[i] = j; break
    return out


def slope(b, x):
    A = np.c_[x, np.ones_like(x)]; coef = np.linalg.lstsq(A, b, rcond=None)[0]
    return {'slope': float(coef[0]), 'pearson': float(np.corrcoef(x, b)[0, 1])}


def main():
    start = time.monotonic(); mlflow.set_tracking_uri(tracking_uri()); client = MlflowClient()
    exp = client.get_experiment_by_name('word-energy-sense-mechanism-gate')
    with np.load(artifact_dir(client, DATA_RUN)/'dataset/windows.npz', allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    pool = data['pool_center_counts'].astype(float); prior = .25*np.log(pool + 1.0)
    tcount = np.bincount(data['train_center'], minlength=V).astype(float)
    log_uni = np.log(tcount + 1) - np.log((tcount + 1).sum())
    pt = tcount[tcount > 0]/tcount.sum(); train_entropy = float(-(pt*np.log(pt)).sum())
    ranks = np.argsort(np.argsort(tcount)); fdec = (ranks*10)//V; fquin = (ranks*5)//V
    splits = {name: (data[f'{name}_center'], data[f'{name}_cues'], data[f'{name}_k']) for name in ('train', 'gate')}
    rng = np.random.default_rng(SEED)
    donor = {name: donors(c, k, fdec, rng) for name, (c, q, k) in splits.items()}
    rows = {}; summary = {'L_uni_addone': {}, 'train_empirical_entropy': train_entropy, 'models': {}}
    for name, (c, q, k) in splits.items():
        summary['L_uni_addone'][name] = float(-log_uni[c].mean())
        summary[f'swap_coverage_{name}'] = float((donor[name] >= 0).mean())
    for arm in ('Du', 'V1u'):
        for seed in SEEDS:
            rid, p = latest(client, exp, f'stage2-{arm}-seed{seed}'); key = f'{arm}:{seed}'; rec = {'run_id': rid}
            if arm == 'Du':
                lq_ctr = lnorm(unary_logits(p['biases'], p['internal'])); lq_cue = lnorm(unary_logits(p['cue_biases'], p['cue_internal']))
                g = 6.0*expit(float(p['strength']))*softmax(p['interaction']); rec['lambda'] = float(g.sum()); qT = np.exp(lq_ctr).T
                feat = lambda cc, qq, kk: ising_fields(lq_cue, g, qq, kk)

                def score(f):
                    fm = f.max(1, keepdims=True); return prior[None] + np.log(np.exp(f - fm)@qT) + fm
                fbar = ising_fields(lq_cue, g, splits['train'][1], splits['train'][2]).mean(0)
                bias = logsumexp(lq_ctr + fbar[None], axis=1)
            else:
                emb, cemb, sc6 = p['emb'], p['ctx_emb'], 6.0*expit(float(p['scale']))
                feat = lambda cc, qq, kk: vector_ctx(cemb, qq, kk)

                def score(x):
                    return prior[None] + sc6*x@emb[:V].T
                fbar = vector_ctx(cemb, splits['train'][1], splits['train'][2]).mean(0)
                bias = sc6*emb[:V]@fbar
            rec['bias_slope_vs_log_train_count'] = slope(bias, np.log(tcount + 1))
            rec['bias_slope_vs_log_pool_count'] = slope(bias, np.log(pool + 1))
            for name, (c, q, k) in splits.items():
                f = feat(c, q, k); real = ce_rows(score, f, c); avg = ce_rows(score, np.broadcast_to(fbar, f.shape), c)
                zero = ce_rows(score, np.zeros_like(f), c); ok = donor[name] >= 0
                swap = np.full(len(c), np.nan); swap[ok] = ce_rows(score, f[donor[name][ok]], c[ok])
                rows[(key, name)] = {'real': real, 'avg': avg, 'zero': zero, 'swap': swap}
                rec[name] = {'L_real': float(real.mean()), 'L_avg': float(avg.mean()), 'L_prior': float(zero.mean()),
                             'W': float((avg - real).mean()), 'bias_gain': float((zero - avg).mean()),
                             'P': float(np.nanmean(swap - real)), 'L_real_minus_L_uni': float(real.mean() + log_uni[c].mean())}
            gc = splits['gate'][0]; r = rows[(key, 'gate')]
            rec['gate_W_by_train_freq_quintile'] = [float((r['avg'] - r['real'])[fquin[gc] == b].mean()) for b in range(5)]
            summary['models'][key] = rec; print(key, json.dumps({n: rec[n] for n in ('train', 'gate')}), flush=True)
    # GATE article bootstrap, three seeds averaged inside each replicate
    doc = data['gate_doc']; docs = np.unique(doc); bydoc = [np.flatnonzero(doc == d) for d in docs]
    brng = np.random.default_rng(SEED); boot = {f'{arm}:{q}': [] for arm in ('Du', 'V1u') for q in ('W', 'P', 'L_real_minus_L_uni')}
    luni_g = -log_uni[splits['gate'][0]]
    for _ in range(N_BOOT):
        idx = np.concatenate([bydoc[i] for i in brng.integers(len(docs), size=len(docs))])
        for arm in ('Du', 'V1u'):
            vals = {'W': [], 'P': [], 'L_real_minus_L_uni': []}
            for seed in SEEDS:
                r = rows[(f'{arm}:{seed}', 'gate')]
                vals['W'].append((r['avg'][idx] - r['real'][idx]).mean())
                vals['P'].append(np.nanmean(r['swap'][idx] - r['real'][idx]))
                vals['L_real_minus_L_uni'].append(r['real'][idx].mean() - luni_g[idx].mean())
            for q_, v in vals.items():
                boot[f'{arm}:{q_}'].append(float(np.mean(v)))
    summary['gate_bootstrap'] = {k: {'mean': float(np.mean(v)), 'ci95': np.quantile(v, [.025, .975]).tolist()} for k, v in boot.items()}
    summary['n_gate_articles'] = int(len(docs)); summary['elapsed_seconds'] = time.monotonic() - start
    summary['limits'] = ('existing checkpoints only; prior uses pool counts incl. GATE (leak, reported); swap not article-matched; '
                         'GATE is development data used many times; CPU classical exact enumeration; no SemCor')
    mlflow.set_experiment('word-energy-sense-mechanism-gate')
    with mlflow.start_run(run_name='r4a-measurement-audit') as run:
        mlflow.set_tags({'stage': 'r4a', 'semcor_read': 'false', 'training': 'none'})
        log_contract(mlflow, RunContract('classical', 'cpu_gpu_simulator', 'R4a audit of Du (Ising6 star) and V1u (vector) checkpoints',
                     'O1 score = prior_w + log sum_s q_w(s) prod_c m_c(s) (Ising) or prior_w + s e_w.ctx (vector); CE in nats',
                     'spins {-1,+1} / vectors', 'beta=1 absorbed', 'exact enumeration of 64 states, no sampler', SEED, DATA_RUN,
                     'stage2 TRAIN 200k / GATE 20k fit windows; holdout and SemCor untouched', 'star 1 center + 2-4 leaves',
                     summary['limits']), {k: v for k, v in summary.items() if k != 'models'})
        mlflow.log_dict(summary, 'results.json'); mlflow.log_artifact(str(Path(__file__)), 'source_snapshot')
        print('RUN', run.info.run_id); print(json.dumps(summary['gate_bootstrap'], indent=1))


if __name__ == '__main__':
    main()
