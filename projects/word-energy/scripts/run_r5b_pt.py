"""Pindaan 24 / R5b (spec frozen in commit f3aa70e): kappa-ladder Hamiltonian replica exchange in THRML on the six R5 toys.

Replica s uses the R5 toy IB2 parameters with kappa <- s*kappa and its own recomputed emission normaliser bias Delta_s;
s = 1 is exactly the R5 graph. Each segment: 2 block-Gibbs sweeps per replica (full state kept), then a deterministic
even/odd (DEO) round of adjacent full-energy Metropolis swaps on the host (float64). Readout: h in the cold slot (s = 1).
Jobs (one per Modal container): ('o1pt', i), ('o1base', i), ('o2pt', i, j) for toy window i and held-out position j.
"""
from pathlib import Path
import json, sys, time
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import run_r5_thrml as R
from word_energy.ising.exact_training import _imports

LADDER = (1., .7, .5, .35, .25); C = 32; WARM_SEG, N_SEG, SWEEPS = 500, 2000, 2
BASE = (5000, 10000, 2); Z_MAX, RHAT_MAX, ESS_MIN = 4.0, 1.05, 400; CONST_TOL = 1e-12


# ---------------------------------------------------------------- Hamiltonians

def scaled(p, s):
    q = {k: np.array(v, copy=True) for k, v in p.items()}; q['kappa'] = s*q['kappa']; return q


def ladder(p, w, cues, ladder=LADDER):
    """[(b, edges, J, logZ_w)] per replica, each with its own recomputed normaliser bias."""
    out = []
    for s in ladder:
        q = scaled(p, s); _, _, _, logZ = R.classical(q); b, e, J = R.mapping(q, logZ, w, cues); out.append((b, e, J, logZ[w]))
    return out


def energy(S, b, edges, J):
    """E = -(b.s + sum J s s) for S of shape (C, n) in {-1,+1}."""
    return -R.log_weight(S, b, edges, J)


def accept_prob(Ei_x, Ej_y, Ei_y, Ej_x):
    return np.minimum(1.0, np.exp(np.minimum(0.0, Ei_x + Ej_y - Ei_y - Ej_x)))


def to_spins(blocks_state, idx, n):
    S = np.empty((blocks_state[0].shape[0], n))
    for arr, ix in zip(blocks_state, idx):
        S[:, ix] = 2*np.asarray(arr, dtype=np.float64) - 1
    return S


class RoundTrips:
    """Counts, per chain, complete cycles slot 0 -> top slot -> slot 0 of a replica identity.
    phase 0: not yet seen at slot 0; 1: seen at slot 0, heading to top; 2: reached top, heading back."""
    def __init__(self, n_chains, n_rep):
        self.phase = np.zeros((n_chains, n_rep), int); self.count = np.zeros(n_chains, int); self.top = n_rep - 1

    def update(self, labels):
        rows = np.arange(labels.shape[0])
        bottom = labels[:, 0]; ph = self.phase[rows, bottom]; self.count += (ph == 2).astype(int); self.phase[rows, bottom] = 1
        top = labels[:, self.top]; ph = self.phase[rows, top]; self.phase[rows, top] = np.where(ph == 1, 2, ph)


# ---------------------------------------------------------------- PT run

def pt_run(models, key, rng, warm=WARM_SEG, n=N_SEG):
    jax, jnp, _ = _imports()
    from thrml import SamplingSchedule, sample_states
    from thrml.models import IsingSamplingProgram, hinton_init
    R_ = len(models); seg = SamplingSchedule(n_warmup=SWEEPS, n_samples=1, steps_per_sample=1); steps, states = [], []
    nlen = len(models[0][0]); idx = R.coloring((nlen - 1)//R.D)
    for r, (b, e, J, _) in enumerate(models):
        model, nodes, blocks = R.thrml_model(b, e, J); prog = IsingSamplingProgram(model, blocks, [])
        steps.append(jax.jit(jax.vmap(lambda i, k, prog=prog, blocks=blocks: [x[-1] for x in sample_states(k, prog, seg, i, [], blocks)])))
        key, ki = jax.random.split(key); states.append([np.array(a) for a in hinton_init(ki, model, blocks, (C,))])
    labels = np.tile(np.arange(R_), (C, 1)); acc = np.zeros(R_ - 1); tried = np.zeros(R_ - 1); rt = RoundTrips(C, R_); cold = []
    for t in range(warm + n):
        for r in range(R_):
            key, kr = jax.random.split(key); states[r] = [np.array(a) for a in steps[r]([jnp.asarray(a) for a in states[r]], jax.random.split(kr, C))]
        S = [to_spins(st, idx, nlen) for st in states]
        for i in range(t % 2, R_ - 1, 2):
            (bi, ei, Ji, _), (bj, ej, Jj, _) = models[i], models[i + 1]
            pa = accept_prob(energy(S[i], bi, ei, Ji), energy(S[i + 1], bj, ej, Jj), energy(S[i + 1], bi, ei, Ji), energy(S[i], bj, ej, Jj))
            sw = rng.random(C) < pa; acc[i] += sw.sum(); tried[i] += C
            for blk in range(len(idx)):
                a, c = states[i][blk].copy(), states[i + 1][blk].copy(); states[i][blk][sw], states[i + 1][blk][sw] = c[sw], a[sw]
            Si, Sj = S[i].copy(), S[i + 1].copy(); S[i][sw], S[i + 1][sw] = Sj[sw], Si[sw]
            li, lj = labels[:, i].copy(), labels[:, i + 1].copy(); labels[sw, i], labels[sw, i + 1] = lj[sw], li[sw]
        rt.update(labels)
        if t >= warm:
            cold.append(np.asarray(states[0][0])[:, 0].astype(np.float64))
    x = np.stack(cold, 1)
    return x, {'acceptance_per_edge': (acc/np.maximum(tried, 1)).tolist(), 'round_trips_per_chain': rt.count.tolist(),
               'cold_flips_per_chain': np.abs(np.diff(x, axis=1)).sum(1).astype(int).tolist()}


def baseline_run(b, e, J, key):
    jax, jnp, _ = _imports()
    from thrml import SamplingSchedule, sample_states
    from thrml.models import IsingSamplingProgram, hinton_init
    model, nodes, blocks = R.thrml_model(b, e, J); prog = IsingSamplingProgram(model, blocks, [])
    sched = SamplingSchedule(n_warmup=BASE[0], n_samples=BASE[1], steps_per_sample=BASE[2]); ki, kr = jax.random.split(key)
    run = jax.jit(jax.vmap(lambda i, k: sample_states(k, prog, sched, i, [], [blocks[0]])))
    out = run(hinton_init(ki, model, blocks, (C,)), jax.random.split(kr, C))[0]
    return np.asarray(out[..., 0]).astype(np.float64)


def stats_fc(x):
    """R5 chain_stats plus the fail-closed degeneracy flag (pooled variance zero = all chains constant)."""
    st = R.chain_stats(x); st['degenerate'] = bool(x.var() == 0); return st


# ---------------------------------------------------------------- jobs

def jobs():
    _, wins = R.toy(); out = []
    for i, (_, cues) in enumerate(wins):
        out += [('o1pt', i, -1), ('o1base', i, -1)] + [('o2pt', i, j) for j in range(len(cues))]
    return out


def run_job(kind, i, j):
    jax, _, _ = _imports(); t0 = time.monotonic(); p, wins = R.toy(); w, cues = wins[i]
    key = jax.random.fold_in(jax.random.fold_in(jax.random.key(24), i), {'o1pt': 0, 'o1base': 1, 'o2pt': 2}[kind]*10 + j + 1)
    rng = np.random.default_rng(np.random.SeedSequence([24, i, j + 1, {'o1pt': 0, 'o1base': 1, 'o2pt': 2}[kind]]))
    f, P, sc, logZ = R.classical(p)
    if kind == 'o1base':
        b, e, J = R.mapping(p, logZ, w, cues); x = baseline_run(b, e, J, key); extra = {'replica_sweeps_per_chain': BASE[0] + BASE[1]*BASE[2]}
    else:
        use = cues if kind == 'o1pt' else cues[:j] + cues[j + 1:]
        x, extra = pt_run(ladder(p, w, use), key, rng); extra['replica_sweeps_per_chain'] = len(LADDER)*SWEEPS*(WARM_SEG + N_SEG)
    st = stats_fc(x); res = {'kind': kind, 'i': i, 'j': j, 'w': w, 'cues': cues, **st, **extra, 'seconds': time.monotonic() - t0}
    if kind == 'o2pt':
        em = R.emission(sc, logZ, w, cues[j]); ex = float(R.exact_heldout(f, P, w, cues)[j]); dif = abs(em[0] - em[1])
        res.update(exact=ex, value=float(st['mean']*em[0] + (1 - st['mean'])*em[1]), se_value=float(dif*st['se']), constant_observable=bool(dif < CONST_TOL))
    else:
        res.update(exact=R.exact_posterior(f, P, w, cues), value=st['mean'], se_value=st['se'], constant_observable=False)
    res['ess_per_1000_replica_sweeps'] = res['ess']/(res['replica_sweeps_per_chain']*C/1000)
    return res


# ---------------------------------------------------------------- mapping check and decision

def mapping_check():
    p, wins = R.toy(); _, _, _, logZ = R.classical(p); rows = []; ok = True
    for i, (w, cues) in enumerate(wins):
        b1, e1, J1 = R.mapping(p, logZ, w, cues); m = ladder(p, w, cues)
        same = np.array_equal(m[0][0], b1) and m[0][1] == e1 and np.array_equal(m[0][2], J1); worst = 0.
        for s, (b, e, J, _) in zip(LADDER, m):
            q = scaled(p, s); f, P, _, _ = R.classical(q); worst = max(worst, abs(R.brute_posterior(b, e, J) - R.exact_posterior(f, P, w, cues)))
        rows.append({'i': i, 's1_equals_r5': bool(same), 'max_brute_minus_formula': worst}); ok &= same and worst <= 1e-10
    return ok, rows


def classify(r):
    if r['kind'] == 'o1base':
        return 'baseline'
    if r['degenerate']:
        return 'inconclusive_degenerate'
    if r['rhat'] > RHAT_MAX or r['ess'] < ESS_MIN:
        return 'not_converged'
    if r['constant_observable']:
        return 'constant_observable'
    return 'ok'


def decide_rule(mapping_ok, results):
    if not mapping_ok:
        return 'pt_mapping_error'
    comps = [r for r in results if r['kind'] != 'o1base']
    if any(classify(r) in ('inconclusive_degenerate', 'not_converged') for r in comps):
        return 'pt_not_converged'
    zs = [(r['value'] - r['exact'])/r['se_value'] for r in comps if classify(r) == 'ok' and r['se_value'] > 0]
    if any(classify(r) == 'ok' and r['se_value'] == 0 for r in comps):
        return 'pt_not_converged'
    return 'pt_matches_exact' if all(abs(z) <= Z_MAX for z in zs) else 'pt_mismatch'


if __name__ == '__main__':
    if sys.argv[1] == 'job':
        print(json.dumps(run_job(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))))
