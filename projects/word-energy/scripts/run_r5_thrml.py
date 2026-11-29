"""Pindaan 23 / R5 (spec frozen in commit e64a41f): IB2 classical-exact <-> THRML equivalence fixture.

One window (center w, cues c_1..c_k) of IB2 maps to a star Ising graph (spins in {-1,+1}, THRML bool True = +1, beta = 1,
E = -(sum b s + sum J s s)):
  h:        bias pi_w/2 + Delta_w,  Delta_w = -(k/2)[log Z_w(+1) - log Z_w(-1)]   (emission normaliser, computed classically)
  u_{j,d}:  bias a_{w,d} + 2.5 tanh(biases_{c_j,d})        (one leaf block per cue occurrence; repeats get independent copies)
  h-u_{j,d}: J = kappa_{w,d};   u_{j,d}-u_{j,d'}: J = 2 tanh(internal_{c_j,(d,d')}) (pairs in itertools.combinations order)
Colouring: {h}, then {u_{j,d}: all j} for d = 0..5 (7 blocks).
Oracles: IB2 analytic formula (ising_selector_b) and brute-force enumeration of the mapped graph (k <= 3).
O1 r(h=+1 | all cues) sampled by THRML; O2 held-out-cue probability = THRML r(h | other cues) x classical normalised emission (hybrid).

Usage (project root, .venv python):  run_r5_thrml.py run
"""
from itertools import combinations
from pathlib import Path
import json, sys, time
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from word_energy.ising.exact_training import _imports
from word_energy import ising_selector_b as IBm

D = 6; PAIRS = list(combinations(range(D), 2)); C = 32; N_WARM, N_SAMP, STEPS = 1000, 2000, 2
Z_MAX = 4.0; RHAT_MAX = 1.05; ESS_MIN = 400; TOL_MAP = 1e-10; TOL_E = 1e-9
P21 = ('loo_warm', 20261221, 'mixed', 17); REAL_CENTER = 10; EXPERIMENT = 'word-energy-sense-mechanism-gate'


# ---------------------------------------------------------------- fixtures (R5.2)

def toy():
    p = {k: np.asarray(v) for k, v in IBm.init_params(2026, 3, 12, 'IB2').items()}
    rng = np.random.default_rng(np.random.SeedSequence([23, 1])); p['kappa'] = 1.5*rng.normal(size=p['kappa'].shape); p['pi'] = np.array([.8, -.5, 0.])
    wr = np.random.default_rng(np.random.SeedSequence([23, 2])); wins = []
    for i, k in enumerate((2, 2, 2, 3, 3, 3)):
        cues = [int(x) for x in wr.integers(0, 12, k)]
        if i == 5:
            cues[1] = cues[0]                                            # one repeated cue (spec R5.2)
        wins.append((i % 3, cues))
    return p, wins


def real(client=None):
    from mlflow.tracking import MlflowClient
    from word_energy.tracking import tracking_uri
    from scripts import run_ising_b_warm as W, run_ising_b_purity as P
    client = client or MlflowClient(tracking_uri()); exp = client.get_experiment_by_name(EXPERIMENT)
    arm, g, cond, seed = P21; data = P.generate17(g, cond)
    run, _, p = W.load(client, exp, arm, g, cond, seed, P.data_hash(data))
    idx = np.flatnonzero(data['eval_center'] == REAL_CENTER)[:4]
    wins = [(REAL_CENTER, [int(c) for c in data['eval_cues'][i] if c >= 0]) for i in idx]
    return {k: np.asarray(v) for k, v in p.items()}, wins, run.info.run_id


# ---------------------------------------------------------------- classical quantities

def classical(p):
    """scores[w, z, c] (z=0 <-> h=+1) and log Z_w(h) from the IB2 functions (float64)."""
    _, jnp, _ = _imports(); f = IBm.make_functions(); P = {k: jnp.asarray(v) for k, v in p.items()}
    n_c = p['a'].shape[0]; sc = np.asarray(f['scores'](P, jnp.arange(n_c)))
    m = sc.max(-1, keepdims=True); logZ = (m + np.log(np.exp(sc - m).sum(-1, keepdims=True)))[..., 0]
    return f, P, sc, logZ


def exact_posterior(f, P, w, cues):
    _, jnp, _ = _imports(); u = np.full((1, 4), -1); u[0, :len(cues)] = cues
    return float(np.asarray(f['posterior'](P, jnp.asarray([w]), jnp.asarray(u)))[0, 0])


def exact_heldout(f, P, w, cues):
    """p(c_j | w, other cues) for every position j, from the original leave-one-out CE."""
    _, jnp, _ = _imports(); u = np.full((1, 4), -1); u[0, :len(cues)] = cues
    lj, _ = f['per_position_loss'](P, jnp.asarray([w]), jnp.asarray(u))
    return np.exp(-np.asarray(lj)[0, :len(cues)])


def emission(sc, logZ, w, c):
    """p(c | w, h) for h = +1, -1."""
    return np.exp(sc[w, :, c] - logZ[w])


# ---------------------------------------------------------------- mapping (R5.1)

def mapping(p, logZ, w, cues, with_delta=True):
    """Ising parameters of the star graph. Node 0 = h, node 1 + 6j + d = u_{j,d}. Returns (b, edges, J)."""
    k = len(cues); b = np.zeros(1 + D*k); edges, J = [], []
    delta = -(k/2)*(logZ[w, 0] - logZ[w, 1]) if with_delta else 0.
    b[0] = p['pi'][w]/2 + delta
    for j, c in enumerate(cues):
        base = 1 + D*j; b[base:base + D] = p['a'][w] + 2.5*np.tanh(p['biases'][c])
        for d in range(D):
            edges.append((0, base + d)); J.append(p['kappa'][w, d])
        it = 2*np.tanh(p['internal'][c])
        for e, (d1, d2) in enumerate(PAIRS):
            edges.append((base + d1, base + d2)); J.append(it[e])
    return b, edges, np.array(J)


def log_weight(s, b, edges, J):
    """log P~(s) = sum b s + sum J s s for s of shape (..., n) in {-1,+1} (= -E with beta = 1)."""
    e = np.array(edges); return s@b + (s[..., e[:, 0]]*s[..., e[:, 1]])@J


def brute_posterior(b, edges, J):
    n = len(b); st = 2*((np.arange(1 << n)[:, None] >> np.arange(n)) & 1) - 1
    lw = log_weight(st.astype(np.float64), b, edges, J); m = lw.max(); w = np.exp(lw - m)
    return float(w[st[:, 0] == 1].sum()/w.sum())


def coloring(k):
    """Index blocks: [h], then leaf dimension d across all cues."""
    return [[0]] + [[1 + D*j + d for j in range(k)] for d in range(D)]


def valid_coloring(blocks, edges):
    where = {i: bi for bi, blk in enumerate(blocks) for i in blk}
    return all(where[a] != where[c] for a, c in edges) and sorted(where) == list(range(len(where)))


# ---------------------------------------------------------------- THRML

def thrml_model(b, edges, J):
    jax, jnp, _ = _imports()
    from thrml import Block, SpinNode
    from thrml.models import IsingEBM
    nodes = [SpinNode() for _ in range(len(b))]
    model = IsingEBM(nodes, [(nodes[i], nodes[j]) for i, j in edges], jnp.asarray(b), jnp.asarray(J), jnp.array(1.0))
    blocks = [Block([nodes[i] for i in blk]) for blk in coloring((len(b) - 1)//D)]
    return model, nodes, blocks


def thrml_energy_check(b, edges, J, n=100, seed=0):
    """max |E_thrml(s) + log_weight(s)| over n random states."""
    _, jnp, _ = _imports(); model, nodes, blocks = thrml_model(b, edges, J); rng = np.random.default_rng(seed); worst = 0.
    idx = coloring((len(b) - 1)//D)
    for _ in range(n):
        s = rng.choice([-1., 1.], size=len(b))
        e = float(model.energy([jnp.asarray(s[blk] > 0) for blk in idx], blocks)); worst = max(worst, abs(e + log_weight(s, b, edges, J)))
    return worst


def sample_h(b, edges, J, key):
    """C chains of block Gibbs; returns (C, n_samples) indicator of h = +1."""
    jax, jnp, _ = _imports()
    from thrml import SamplingSchedule, sample_states
    from thrml.models import IsingSamplingProgram, hinton_init
    model, nodes, blocks = thrml_model(b, edges, J); program = IsingSamplingProgram(model, blocks, [])
    sched = SamplingSchedule(n_warmup=N_WARM, n_samples=N_SAMP, steps_per_sample=STEPS)
    k_init, k_run = jax.random.split(key); init = hinton_init(k_init, model, blocks, (C,))
    run = jax.jit(jax.vmap(lambda i, k: sample_states(k, program, sched, i, [], [blocks[0]])))
    out = run(init, jax.random.split(k_run, C))[0]
    return np.asarray(out[..., 0]).astype(np.float64)


def chain_stats(x):
    """x (C, n): mean, SE from chain means, split-R-hat, batch-means ESS (chains as batches)."""
    Cn, n = x.shape; m = x.mean(1); mean = float(m.mean()); se = float(m.std(ddof=1)/np.sqrt(Cn))
    h = n//2; sp = np.concatenate([x[:, :h], x[:, h:2*h]]); sm = sp.mean(1); W = sp.var(1, ddof=1).mean(); B = h*sm.var(ddof=1)
    rhat = float(np.sqrt(((h - 1)/h*W + B/h)/W)) if W > 0 else (1.0 if B == 0 else float('inf'))
    var = x.var(ddof=1); ess = float(var*Cn/m.var(ddof=1)) if m.var(ddof=1) > 0 else float(Cn*n)
    return {'mean': mean, 'se': se, 'rhat': rhat, 'ess': min(ess, float(Cn*n))}


# ---------------------------------------------------------------- decision (R5.4)

def decide_rule(m0_ok, converged, zs):
    if not m0_ok:
        return 'mapping_not_exact'
    if not converged:
        return 'sampler_not_converged'
    return 'thrml_matches_exact' if all(abs(z) <= Z_MAX for z in zs) else 'thrml_mismatch'


def m0(p, logZ, f, P, wins):
    rows = []
    for w, cues in wins:
        b, e, J = mapping(p, logZ, w, cues); r = {'w': w, 'cues': cues, 'energy_max_abs': thrml_energy_check(b, e, J), 'coloring_ok': valid_coloring(coloring(len(cues)), e)}
        if len(cues) <= 3:
            r['brute_minus_formula'] = brute_posterior(b, e, J) - exact_posterior(f, P, w, cues)
        rows.append(r)
    ok = all(r['coloring_ok'] and r['energy_max_abs'] <= TOL_E and abs(r.get('brute_minus_formula', 0.)) <= TOL_MAP for r in rows)
    return ok, rows


def run():
    jax, jnp, _ = _imports(); import thrml, importlib.metadata as md
    t0 = time.monotonic(); key = jax.random.key(23)
    pt, wt = toy(); pr, wr, real_run = real()
    sets = {'toy': (pt, wt), 'real': (pr, wr)}; out = {'m0': {}, 'windows': []}; m0_ok = True
    for name, (p, wins) in sets.items():
        f, P, sc, logZ = classical(p); ok, rows = m0(p, logZ, f, P, wins); out['m0'][name] = rows; m0_ok &= ok
    if not m0_ok:
        return finish(out, 'mapping_not_exact', t0, real_run, md.version('thrml'))
    zs, conv = [], True
    for name, (p, wins) in sets.items():
        f, P, sc, logZ = classical(p)
        for w, cues in wins:
            key, k1, k2 = jax.random.split(key, 3); b, e, J = mapping(p, logZ, w, cues)
            r_ex = exact_posterior(f, P, w, cues); st = chain_stats(sample_h(b, e, J, k1)); z = (st['mean'] - r_ex)/st['se'] if st['se'] > 0 else 0.
            b0, e0, J0 = mapping(p, logZ, w, cues, with_delta=False); st0 = chain_stats(sample_h(b0, e0, J0, k2))
            logit = p['pi'][w] + sum(sc[w, 0, c] - sc[w, 1, c] for c in cues); r_nod = float(1/(1 + np.exp(-logit)))
            row = {'set': name, 'w': w, 'cues': cues, 'k': len(cues), 'O1': {'exact': r_ex, **st, 'z': z},
                   'neg_control_no_delta': {'exact_no_delta': r_nod, 'abs_exact_shift': abs(r_nod - r_ex), 'sampled_no_delta': st0['mean'], 'se': st0['se']}}
            zs.append(z); conv &= st['rhat'] <= RHAT_MAX and st['ess'] >= ESS_MIN
            ho_ex = exact_heldout(f, P, w, cues); o2 = []
            for j in range(len(cues)):
                others = cues[:j] + cues[j + 1:]; key, kj = jax.random.split(key); bj, ej, Jj = mapping(p, logZ, w, others)
                sj = chain_stats(sample_h(bj, ej, Jj, kj)); em = emission(sc, logZ, w, cues[j])
                ph = sj['mean']*em[0] + (1 - sj['mean'])*em[1]; se = abs(em[0] - em[1])*sj['se']; zj = (ph - ho_ex[j])/se if se > 0 else 0.
                o2.append({'j': j, 'exact': float(ho_ex[j]), 'hybrid': float(ph), 'se': float(se), 'z': float(zj), 'rhat': sj['rhat'], 'ess': sj['ess']})
                zs.append(zj); conv &= sj['rhat'] <= RHAT_MAX and sj['ess'] >= ESS_MIN
            row['O2'] = o2; out['windows'].append(row)
            print(json.dumps({'set': name, 'w': w, 'k': len(cues), 'r_exact': round(r_ex, 4), 'r_hat': round(st['mean'], 4), 'z': round(z, 2),
                              'rhat': round(st['rhat'], 3), 'ess': round(st['ess']), 'o2_z': [round(o['z'], 2) for o in o2]}), flush=True)
    return finish(out, decide_rule(True, conv, zs), t0, real_run, md.version('thrml'), zs)


def finish(out, verdict, t0, real_run, thrml_version, zs=()):
    import mlflow
    from word_energy.tracking import RunContract, log_contract, tracking_uri
    out.update(verdict=verdict, max_abs_z=float(max((abs(z) for z in zs), default=0.)), n_comparisons=len(zs), seconds=time.monotonic() - t0,
               schedule={'n_warmup': N_WARM, 'n_samples': N_SAMP, 'steps_per_sample': STEPS, 'chains': C}, real_checkpoint_run=real_run)
    mlflow.set_tracking_uri(tracking_uri()); mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name='r5-thrml-fixture') as run:
        mlflow.set_tags({'stage': 'pindaan23-r5', 'execution_tier': 'thrml_simulator', 'device_class': 'cpu_gpu_simulator', 'backend': f'thrml {thrml_version}',
                         'verdict': verdict, 'semcor_read': 'false', 'pw_read': 'false', 'training': 'none'})
        log_contract(mlflow, RunContract('thrml_simulator', 'cpu_gpu_simulator', 'R5: IB2 window as star Ising graph sampled by THRML vs classical exact',
                     'E(s) = -(sum b s + sum J s s); h bias includes classically computed emission normaliser Delta_w', 'spins {-1,+1}; THRML bool True=+1',
                     'beta = 1', f'THRML block Gibbs, 7 colour blocks, {C} chains, warmup {N_WARM}, {N_SAMP} samples x {STEPS} steps', 23,
                     f'toy (IB2 init 2026, V=12) + P21 checkpoint {real_run}', 'synthetic only; no PW, SemCor, holdout, GATE', 'star: h + k K6 leaf cliques',
                     'simulator, not hardware; emission normaliser computed classically; O2 is hybrid'), {'verdict': verdict})
        mlflow.log_dict(out, 'results.json'); mlflow.log_artifact(str(Path(__file__)), 'source_snapshot')
        print('RUN', run.info.run_id)
    print(json.dumps({'verdict': verdict, 'max_abs_z': out['max_abs_z'], 'n_comparisons': out['n_comparisons'], 'seconds': round(out['seconds'])}, indent=1))
    return verdict


if __name__ == '__main__':
    if sys.argv[1:] == ['run']:
        run()
