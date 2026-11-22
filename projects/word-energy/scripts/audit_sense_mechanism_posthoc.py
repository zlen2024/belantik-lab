"""Post-hoc, label-free mechanism diagnostic of the six learnable-W checkpoints.

Exploratory audit after SemCor results were observed. No SemCor, validation or
outer-reserved data is read. Measures how far context can move the exact star
posterior used by evaluate_learnable_w_semcor.posterior, and checks the
flippability bound

    log p(s|ctx)/p(s'|ctx) - [L_t(s) - L_t(s')] <= sum_{i: s_i != s'_i} 2|g_i|

for k cues each with strength g_i/k, by independent full joint enumeration.
"""
from pathlib import Path
import json, sys, time
import mlflow
import numpy as np
from scipy.special import expit, softmax
from mlflow.tracking import MlflowClient
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts.audit_text8_canonical_evaluator import artifact_dir
from scripts.evaluate_learnable_w_semcor import RUNS, STATES, PRODUCTS, q_unary, posterior
from word_energy.tracking import RunContract, log_contract, sha256_file, tracking_uri

SEED = 20261122
DIFF = (STATES[:, None, :] != STATES[None, :, :]).astype(np.float64)  # [s, s', i]


def logits(p):
    return (2.5*np.tanh(p['biases']))@STATES.T + (2*np.tanh(p['internal']))@PRODUCTS.T


def displaceable(L, g):
    """Necessary condition: some s' has unary gap below the bound from the top state."""
    top = L.argmax(1); cap = 2*DIFF[top]@np.abs(g)            # [w, s']
    gap = L[np.arange(len(L)), top][:, None] - L; gap[np.arange(len(L)), top] = np.inf
    return np.any(gap < cap, axis=1)


def local_modes(q, floor=.02):
    nb = np.array([[int(np.flatnonzero((DIFF[s].sum(1) == 1) & (DIFF[s, :, i] == 1))[0]) for i in range(6)] for s in range(64)])
    return np.sum((q[:, :, None] > q[:, nb]).all(2) & (q > floor), axis=1)


def joint_two_cue(q, g, t, c1, c2):
    """Independent reference: enumerate (s, t1, t2) jointly, k=2, strength g/2."""
    K = np.exp((STATES*(g/2))@STATES.T)                     # K[s,t]
    joint = q[t][:, None, None]*q[c1][None, :, None]*q[c2][None, None, :]*K[:, :, None]*K[:, None, :]
    m = joint.sum((1, 2)); return m/m.sum()


def main():
    start = time.monotonic(); mlflow.set_tracking_uri(tracking_uri()); client = MlflowClient()
    rng = np.random.default_rng(SEED); out = {}; fixture_max_err = 0.; bound_max_excess = -np.inf
    for seed, ids in RUNS.items():
        for arm, rid in zip(('fixed', 'learned'), ids):
            root = artifact_dir(client, rid); cfg = json.loads((root/'config.json').read_text()); cp = root/'results/checkpoint.npz'
            assert cfg['arm'] == arm and cfg['seed'] == seed and sha256_file(cp) == cfg['checkpoint_sha256']
            with np.load(cp, allow_pickle=False) as z: p = {k: z[k] for k in z.files}
            L = logits(p); q = q_unary(p); assert np.allclose(softmax(L, axis=1), q, atol=1e-13)
            r = softmax(p['interaction']); lam = float(1.5*expit(p['strength'])); g = lam*r; n = len(q)
            H = -(q*np.log(q)).sum(1); srt = np.sort(L, 1)
            row = {'run_id': rid, 'lambda': lam, 'g': g.tolist(), 'vocab': n,
                   'entropy_median_nats': float(np.median(H)), 'top_mass_median': float(np.median(q.max(1))),
                   'top_gap_median': float(np.median(srt[:, -1]-srt[:, -2])), 'two_lambda': 2*lam,
                   'local_modes_ge2': int((local_modes(q) >= 2).sum()),
                   'G1_displaceable_native': int(displaceable(L, g).sum()),
                   'G1_displaceable_zero': int(displaceable(L, 0*g).sum())}
            for k in (2, 3, 4):
                t = rng.integers(n, size=2000); cues = rng.integers(n, size=(2000, k))
                ex = [{'cues': c.tolist()} for c in cues]
                tv = {}; cache = {}
                for name, lv in (('native', lam), ('zero', 0.)):
                    post = np.stack([posterior(q, r, lv, int(ti), [e], cache)[0] for ti, e in zip(t, ex)])
                    post /= post.sum(1, keepdims=True); tv[name] = .5*np.abs(post-q[t]).sum(1)
                assert tv['zero'].max() < 1e-12
                row[f'G2_random_cue_tv_k{k}'] = {'median': float(np.median(tv['native'])), 'p95': float(np.quantile(tv['native'], .95)), 'max': float(tv['native'].max())}
            for _ in range(50):
                t, c1, c2 = (int(x) for x in rng.integers(n, size=3))
                ref = joint_two_cue(q, g, t, c1, c2)
                imp = posterior(q, r, lam, t, [{'cues': [c1, c2]}], {})[0]; imp = imp/imp.sum()
                fixture_max_err = max(fixture_max_err, float(np.abs(ref-imp).max()))
                change = (np.log(ref)[:, None]-np.log(ref)[None, :]) - (L[t][:, None]-L[t][None, :])
                bound_max_excess = max(bound_max_excess, float((change - 2*DIFF@np.abs(g)).max()))
            out[f'{seed}:{arm}'] = row
    assert fixture_max_err < 1e-12 and bound_max_excess <= 1e-12
    result = {'checkpoints': out, 'independent_two_cue_fixture_max_abs_err': fixture_max_err,
              'bound_max_excess_over_fixture_draws': bound_max_excess, 'rng_seed': SEED, 'elapsed_seconds': time.monotonic()-start,
              'limitations': 'post-hoc after SemCor results; random vocabulary cues, not natural windows; G1 is a necessary condition only; bound fixture is 300 random k=2 draws, not a proof'}
    mlflow.set_experiment('word-energy-sense-mechanism-gate')
    with mlflow.start_run(run_name='posthoc-mechanism-diagnostic-learnable-w') as run:
        log_contract(mlflow, RunContract('classical', 'cpu_gpu_simulator', 'Ising6 lexical star (learnable-W checkpoints)',
                     'q_w(s) ~ exp(L_w(s)); message exp(sum_i (g_i/k) s_i t_i); lower energy = higher score', 'spins {-1,+1}', 'beta=1 absorbed',
                     'exact enumeration of 64 states, no sampler', SEED, 'six checkpoint sha256 in results.json source configs',
                     'no data split read; random vocabulary ids only', 'star: 1 center + k<=4 leaves, 6 spins each, diagonal coupling (degree 1 per spin across edge)',
                     result['limitations']), result)
        mlflow.log_dict(result, 'results.json')
        for k, v in out.items():
            mlflow.log_metric(k.replace(':', '.')+'.G1_displaceable_native', v['G1_displaceable_native'])
            mlflow.log_metric(k.replace(':', '.')+'.G2_tv_k4_median', v['G2_random_cue_tv_k4']['median'])
        for f in (Path(__file__), ROOT/'scripts/evaluate_learnable_w_semcor.py', ROOT/'notes/SENSE_MECHANISM_GATE_PROTOCOL.md'):
            mlflow.log_artifact(str(f), 'source_snapshot')
        print('RUN', run.info.run_id, json.dumps(result, indent=1), flush=True)


if __name__ == '__main__':
    main()
