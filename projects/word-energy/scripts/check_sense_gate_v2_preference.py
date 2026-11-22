"""Pindaan 3 pre-training checks for planted-polysemy v2 (no model is trained).

1. Lexical preference: at λ=5.5 (cap 6.0) the hand-built sense-separating parameters (Bi) must have
   lower train O0 (exact expectation over all negatives) and O1 than each frozen unimodal
   alternative (U_own, U_merge, U_merge3): paired bootstrap over windows (2,000), 95% upper bound of
   loss_Bi - min_U loss_U < 0. λ=1.4 (cap 1.5) is descriptive (registered prediction: unimodal wins).
   N_POLY = largest of (8, 6, 4) that passes; every candidate is reported.
2. For the chosen N_POLY: cue-bag oracle >= 0.90 and Bi witness passes G1, G2, sense at λ=5.5.
Train and validation splits only; the synthetic test split is not read.
"""
from itertools import combinations
from pathlib import Path
import json, sys, time
import mlflow, numpy as np, scipy, sklearn
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts.check_sense_gate_oracle_witness import evaluate
from word_energy.ising.exact_training import _imports
from word_energy.planted_polysemy import V2_N_POLY_CANDIDATES, make_corpus_v2
from word_energy.sense_gate_readout import cue_bag, macro_sense, nb_predict, ridge_predict
from word_energy.sense_gate_training import center_prior, make_functions
from word_energy.star_posterior import StarPosterior, states, unary_logits
from word_energy.tracking import RunContract, log_contract, tracking_uri

D = 6; PAIRS = list(combinations(range(D), 2)); AT = np.arctanh(.999)
SETTINGS = {'required': (6.0, 5.5), 'descriptive': (1.5, 1.4)}
VARIANTS = ('Bi', 'U_own', 'U_merge', 'U_merge3')
BOOT = 2000; BOOT_SEED = 20261122


def point(a):
    return AT*a, AT*np.array([a[i]*a[j] for i, j in PAIRS])


def two_mode(a, c):
    """Modes a and c: bias on agreeing spins, gauge ferromagnet on the differing set."""
    b = np.where(a == c, AT*a, 0.)
    J = np.array([AT*a[i]*a[j] if (a[i] != c[i] and a[j] != c[j]) else 0. for i, j in PAIRS])
    return b, J


def codebook(n):
    """Greedy max-min Hamming codes over the 64 states (deterministic)."""
    S = states(D); chosen = [S[0]]
    while len(chosen) < n:
        dist = np.min([(S != c).sum(1) for c in chosen], 0); chosen.append(S[int(np.argmax(dist))])
    return chosen


def build(corpus, variant):
    V = corpus['config']['vocab_size']; n_poly = corpus['config']['n_poly']; na = 2*n_poly
    b = np.zeros((V, D)); J = np.zeros((V, len(PAIRS))); codes = codebook(corpus['n_centers'])
    acode, pcode = codes[:na], codes[na:]
    anchors = corpus['anchor_clusters']

    def put(ids, a):
        for u in ids:
            b[u], J[u] = point(a)
    for a in range(na):
        b[n_poly+a], J[n_poly+a] = point(acode[a]); put(anchors[a], acode[a])
    for w in range(n_poly):
        a0, a1 = acode[2*w], acode[2*w+1]
        if variant == 'Bi':
            b[w], J[w] = two_mode(a0, a1)
        elif variant == 'U_own':
            b[w], J[w] = point(pcode[w])
        elif variant == 'U_merge':
            b[w], J[w] = point(a0)
        elif variant == 'U_merge3':
            b[w], J[w] = point(a0); b[n_poly+2*w+1], J[n_poly+2*w+1] = point(a0); put(anchors[2*w+1], a0)
        else:
            raise ValueError(variant)
    return b, J


def per_window_losses(jnp, fns, b, J, lam, lam_max, split):
    p = {'biases': jnp.asarray(b), 'internal': jnp.asarray(J), 'interaction': jnp.zeros(D),
         'strength': jnp.asarray(np.log(lam/(lam_max-lam)))}
    o0, o1 = [], []
    for start in range(0, len(split['center']), 512):
        sl = slice(start, start+512)
        sc = np.asarray(fns['center_scores'](p, jnp.asarray(split['cues'][sl]), jnp.asarray(split['k'][sl])))
        t = split['center'][sl]; r = np.arange(len(t)); pos = sc[r, t]
        o1.append(scipy.special.logsumexp(sc, 1) - pos)
        sp = np.logaddexp(0, 1 - pos[:, None] + sc); sp[r, t] = 0
        o0.append(sp.sum(1)/(sc.shape[1]-1))
    return {'O0': np.concatenate(o0), 'O1': np.concatenate(o1)}


def preference(losses):
    rng = np.random.default_rng(BOOT_SEED); n = len(losses['Bi']['O0']); out = {}
    idx = rng.integers(n, size=(BOOT, n))
    for obj in ('O0', 'O1'):
        means = {v: float(losses[v][obj].mean()) for v in VARIANTS}
        boot = losses['Bi'][obj][idx].mean(1) - np.min([losses[v][obj][idx].mean(1) for v in VARIANTS[1:]], 0)
        out[obj] = {'means': means, 'diff_point': means['Bi']-min(means[v] for v in VARIANTS[1:]),
                    'diff_ci95': np.quantile(boot, [.025, .975]).tolist(), 'pass': bool(np.quantile(boot, .975) < 0)}
    out['pass'] = out['O0']['pass'] and out['O1']['pass']
    return out


def oracle(corpus):
    tr, va = corpus['splits']['train'], corpus['splits']['validation']; poly = corpus['polysemous']; V = corpus['config']['vocab_size']
    yf = {int(t): tr['sense'][tr['center'] == t] for t in poly}; ye = {int(t): va['sense'][va['center'] == t] for t in poly}
    out = {}
    for name, norm, pred in (('nb_counts', False, nb_predict), ('ridge_cue_bag', True, lambda a, y, b: ridge_predict(a, y, b, False))):
        f = {int(t): cue_bag(tr['cues'][tr['center'] == t], V, norm) for t in poly}
        e = {int(t): cue_bag(va['cues'][va['center'] == t], V, norm) for t in poly}
        out[name] = macro_sense(poly, f, yf, e, ye, pred)[0]
    out['pass'] = bool(min(out['nb_counts'], out['ridge_cue_bag']) >= .90)
    return out


def main():
    start = time.monotonic(); jax, jnp, _ = _imports(); candidates = {}
    for n_poly in V2_N_POLY_CANDIDATES:
        corpus = make_corpus_v2(n_poly); tr = corpus['splits']['train']; C = corpus['n_centers']
        prior = center_prior(tr['center'], C); row = {'generator_hashes': corpus['hashes']}
        params = {v: build(corpus, v) for v in VARIANTS}
        for label, (lam_max, lam) in SETTINGS.items():
            fns = make_functions(lam_max, C, prior, True)
            losses = {v: per_window_losses(jnp, fns, *params[v], lam, lam_max, tr) for v in VARIANTS}
            row[label] = {'lambda': lam, 'lambda_max': lam_max, **preference(losses)}
        candidates[n_poly] = row
        print(n_poly, json.dumps({k: {o: (v[o]['means'], v[o]['diff_ci95']) for o in ('O0', 'O1')} for k, v in row.items() if k != 'generator_hashes'}), flush=True)
    passing = [n for n in V2_N_POLY_CANDIDATES if candidates[n]['required']['pass']]
    result = {'candidates': {str(k): v for k, v in candidates.items()}, 'passing_n_poly': passing,
              'chosen_n_poly': passing[0] if passing else None}
    if passing:
        corpus = make_corpus_v2(passing[0]); g_req = np.full(D, SETTINGS['required'][1]/D); g_desc = np.full(D, SETTINGS['descriptive'][1]/D)
        result['oracle'] = oracle(corpus); logits = {v: unary_logits(*build(corpus, v)) for v in VARIANTS}
        n = evaluate(StarPosterior(logits['Bi'], g_req, f"v2-Bi-req-{passing[0]}"), corpus, 'native')
        result['witness'] = {'6.0': {'native': n, 'witness_pass': bool(n['G1_poly'] >= .5 and n['G2']['pass'] and n['sense_ridge_standardized'] >= .8)}}
        result['descriptive_gates'] = {f'{v}@{lam}': evaluate(StarPosterior(logits[v], g, f'v2-{v}-{lam}-{passing[0]}'), corpus, v)
                                       for v in VARIANTS for lam, g in ((5.5, g_req), (1.4, g_desc)) if not (v == 'Bi' and lam == 5.5)}
        result['design_valid'] = bool(result['oracle']['pass'] and result['witness']['6.0']['witness_pass'])
        result['generator'] = corpus['config']
    else:
        result['design_valid'] = False
    result.update({'versions': {'numpy': np.__version__, 'scipy': scipy.__version__, 'sklearn': sklearn.__version__, 'jax': jax.__version__},
                   'elapsed_seconds': time.monotonic()-start,
                   'limitations': 'pre-training check; finite list of hand-built unimodal alternatives (necessary, not proof of optimum); critic probe already seen; synthetic test split not read'})
    mlflow.set_tracking_uri(tracking_uri()); mlflow.set_experiment('word-energy-sense-mechanism-gate')
    with mlflow.start_run(run_name='stage1v2-preference-oracle-witness') as run:
        log_contract(mlflow, RunContract('classical', 'cpu_gpu_simulator', 'hand-built Ising6 star parameter sets and cue-bag oracle (v2)',
                     'score(w|ctx)=prior_w+log sum_s q_w(s) prod_c m_c(s); higher score = lower energy', 'spins {-1,+1}', 'beta=1 absorbed',
                     'exact enumeration, no sampler; chain_count/burn_in/sample_count not applicable', BOOT_SEED,
                     json.dumps({k: v['generator_hashes']['train.cues'] for k, v in result['candidates'].items()}),
                     'planted-polysemy v2 train (losses) and validation (gates); test unread', 'star: 1 center + k in {2,3,4} leaves, 6 spins/node; center spin degree 5+k',
                     result['limitations']), {k: v for k, v in result.items() if k != 'descriptive_gates'})
        mlflow.log_dict(result, 'results.json')
        for f in (Path(__file__), ROOT/'word_energy/planted_polysemy.py', ROOT/'word_energy/sense_gate_training.py', ROOT/'word_energy/star_posterior.py',
                  ROOT/'scripts/check_sense_gate_oracle_witness.py', ROOT/'notes/SENSE_MECHANISM_GATE_PROTOCOL.md'):
            mlflow.log_artifact(str(f), 'source_snapshot')
        print('RUN', run.info.run_id); print(json.dumps({k: result.get(k) for k in ('passing_n_poly', 'chosen_n_poly', 'oracle', 'design_valid')}))
        if passing:
            print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk in ('G1_poly', 'G2', 'sense_ridge_standardized')} for k, v in
                              {'Bi@5.5': result['witness']['6.0']['native'], **result['descriptive_gates']}.items()}, indent=0))


if __name__ == '__main__':
    main()
