"""Stage 1 pre-training checks (SENSE_MECHANISM_GATE_PROTOCOL.md §5.1): cue-bag oracle and
hand-built existence witness on the planted-polysemy generator. No model is trained.
Uses train (fit) and validation splits only; the synthetic test split is not read.
"""
from pathlib import Path
import json, sys, time
import mlflow, numpy as np, scipy, sklearn
from scipy.special import logit as inv_sigmoid
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from word_energy.planted_polysemy import make_corpus, window_cues
from word_energy.sense_gate_readout import (cue_bag, g1_fraction, g2_selectivity, macro_sense, nb_predict,
                                            ridge_predict)
from word_energy.star_posterior import StarPosterior, cue_mean_spins, local_mode_count, unary_logits
from word_energy.tracking import RunContract, log_contract, tracking_uri

D = 6
CAPS = {1.5: 1.4, 6.0: 5.5}          # lambda_max -> witness native lambda (inside the cap)
EPS = 1e-3


def by_target(split, targets, fn):
    out = {}
    for t in targets:
        idx = np.flatnonzero(split['center'] == t)
        out[int(t)] = (idx, fn(idx))
    return out


def witness_params(corpus):
    """Hand-built: polysemous centers are symmetric ferromagnets (modes all+/all-, gap 0);
    sense-0 cues pull +, sense-1 cues pull -; monosemous centers and their cues sit at all+;
    noise words are uniform. Raw values are pre-tanh, matching unary_logits."""
    V = corpus['config']['vocab_size']; b = np.zeros((V, D)); J = np.zeros((V, D*(D-1)//2))
    for c in range(corpus['n_centers']):
        J[c] = np.arctanh(1.0/2)                            # coupling 1.0 per internal pair
        if c in set(corpus['monosemous'].tolist()):
            b[c] = np.arctanh(2.0/2.5)
        for s, cluster in enumerate(corpus['clusters'][c]):
            b[cluster] = np.arctanh((2.0 if s == 0 else -2.0)/2.5)
    return unary_logits(b, J)


def evaluate(model, corpus, name):
    tr, va = corpus['splits']['train'], corpus['splits']['validation']
    poly, mono = corpus['polysemous'], corpus['monosemous']
    def posts(split):
        return lambda idx: model.batch(split['center'][idx], [window_cues(split, i) for i in idx])
    fit = by_target(tr, poly, posts(tr)); ev = by_target(va, list(poly)+list(mono), posts(va))
    yf = {t: tr['sense'][i] for t, (i, _) in fit.items()}; ye = {t: va['sense'][i] for t, (i, _) in ev.items()}
    sense, per = macro_sense(poly, {t: x for t, (_, x) in fit.items()}, yf, {t: x for t, (_, x) in ev.items()}, ye,
                             lambda a, y, b: ridge_predict(a, y, b, True))
    g2 = g2_selectivity({t: x for t, (_, x) in ev.items()}, poly, mono, seed=20261122)
    between = []
    for t in poly:
        i, x = ev[int(t)]; s = va['sense'][i]
        between.append(float(np.median(.5*np.abs(x[s == 0][:, None]-x[s == 1][None]).sum(-1))))
    return {'name': name, 'G1_poly': g1_fraction(model.logits, model.g, poly), 'G1_all_centers': g1_fraction(model.logits, model.g, range(corpus['n_centers'])),
            'G2': {k: v for k, v in g2.items() if k != 'per_target'}, 'between_cluster_tv_median': float(np.median(between)),
            'sense_ridge_standardized': sense, 'local_modes_ge2_poly': int((local_mode_count(model.q[poly], D) >= 2).sum()),
            'local_modes_ge2_mono': int((local_mode_count(model.q[mono], D) >= 2).sum())}


def main():
    start = time.monotonic(); corpus = make_corpus(); tr, va = corpus['splits']['train'], corpus['splits']['validation']
    poly = corpus['polysemous']; V = corpus['config']['vocab_size']
    def bag(split, normalise):
        return by_target(split, poly, lambda idx: cue_bag(split['cues'][idx], V, normalise))
    yf = {int(t): tr['sense'][tr['center'] == t] for t in poly}; ye = {int(t): va['sense'][va['center'] == t] for t in poly}
    oracle = {}
    for name, norm, pred in (('nb_counts', False, nb_predict), ('ridge_cue_bag', True, lambda a, y, b: ridge_predict(a, y, b, False))):
        f, e = bag(tr, norm), bag(va, norm)
        oracle[name] = macro_sense(poly, {t: x for t, (_, x) in f.items()}, yf, {t: x for t, (_, x) in e.items()}, ye, pred)[0]
    oracle['pass'] = bool(min(oracle['nb_counts'], oracle['ridge_cue_bag']) >= .90)
    logits = witness_params(corpus); witness = {}
    for cap, lam in CAPS.items():
        g = np.full(D, lam/D); row = {'lambda_max': cap, 'lambda_native': lam, 'raw_strength': float(inv_sigmoid(lam/cap))}
        row['native'] = evaluate(StarPosterior(logits, g, f'witness-native-{cap}'), corpus, 'native')
        row['lambda_eps'] = evaluate(StarPosterior(logits, EPS*g, f'witness-eps-{cap}'), corpus, 'lambda_eps')
        row['g_zero'] = evaluate(StarPosterior(logits, 0*g, f'witness-zero-{cap}'), corpus, 'g_zero')
        q = StarPosterior(logits, g, f'witness-native-{cap}').q
        cms = macro_sense(poly, {int(t): cue_mean_spins(q, [window_cues(tr, i) for i in np.flatnonzero(tr['center'] == t)], D) for t in poly}, yf,
                          {int(t): cue_mean_spins(q, [window_cues(va, i) for i in np.flatnonzero(va['center'] == t)], D) for t in poly}, ye,
                          lambda a, y, b: ridge_predict(a, y, b, True))[0]
        row['cue_mean_spin_ridge'] = cms
        n = row['native']
        row['witness_pass'] = bool(n['G1_poly'] >= .5 and n['G2']['pass'] and n['sense_ridge_standardized'] >= .8)
        row['lambda_eps_control_pass'] = bool(row['lambda_eps']['sense_ridge_standardized'] <= .60)
        witness[str(cap)] = row
    result = {'generator': corpus['config'], 'generator_hashes': corpus['hashes'], 'oracle': oracle, 'witness': witness,
              'versions': {'numpy': np.__version__, 'scipy': scipy.__version__, 'sklearn': sklearn.__version__},
              'elapsed_seconds': time.monotonic()-start,
              'limitations': 'pre-training check; hand-built witness proves existence only for this generator; synthetic test split not read; no training, THRML or hardware'}
    mlflow.set_tracking_uri(tracking_uri()); mlflow.set_experiment('word-energy-sense-mechanism-gate')
    with mlflow.start_run(run_name=f"stage1-oracle-witness-{corpus['config']['version']}") as run:
        log_contract(mlflow, RunContract('classical', 'cpu_gpu_simulator', 'cue-bag oracle (NB, ridge) and hand-built Ising6 star witness',
                     'q_w(s) ~ exp(L_w(s)); message exp(sum_i (g_i/k) s_i u_i); higher score = lower energy', 'spins {-1,+1}', 'beta=1 absorbed',
                     'exact enumeration of 64 states, no sampler; chain_count/burn_in/sample_count not applicable', 20261122,
                     corpus['hashes']['train.cues'], 'planted-polysemy train (fit) and validation; test unread',
                     'star: 1 center + k in {2,3,4} leaves, 6 spins/node; center spin degree 5+k', result['limitations']), result)
        mlflow.log_dict(result, 'results.json')
        for f in (Path(__file__), ROOT/'word_energy/planted_polysemy.py', ROOT/'word_energy/star_posterior.py', ROOT/'word_energy/sense_gate_readout.py', ROOT/'notes/SENSE_MECHANISM_GATE_PROTOCOL.md'):
            mlflow.log_artifact(str(f), 'source_snapshot')
        print('RUN', run.info.run_id); print(json.dumps({k: v for k, v in result.items() if k != 'generator_hashes'}, indent=1))


if __name__ == '__main__':
    main()
