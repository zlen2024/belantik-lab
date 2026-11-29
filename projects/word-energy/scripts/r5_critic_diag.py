"""POST HOC critic diagnostics for R5 (not a registered run). Toy + synthetic P21 slice only.

D1  coupling magnitudes per window.
D2  EXACT autocorrelation of h under the exact THRML schedule (systematic-scan block Gibbs, 7 blocks in order),
    computed by applying the sweep operator K to f = h on the full 2^(1+6k) state space (no sampling).
    Gives exact per-sweep flip probability, integrated autocorrelation time tau and predicted stationary ESS.
D3  THRML rerun (fresh key, frozen schedule) of toy windows: per-chain flip counts, chains that never flip.
D4  dose-response: scale kappa by s in {0.25, 0.5} on toy window 4 (k=3); THRML vs brute force of the SAME scaled graph.
D5  long THRML run on toy window 1 (k=2): 20x more sweeps.
"""
import json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(r'C:\Users\MuhamadDanielHakimiB\Desktop\master\projects\word-energy'); sys.path.insert(0, str(ROOT))
from scripts import run_r5_thrml as R
from word_energy.ising.exact_training import _imports

jax, jnp, _ = _imports()
OUT = {}


def couplings(p, logZ, w, cues):
    b, e, J = R.mapping(p, logZ, w, cues); k = len(cues)
    kap = np.asarray(p['kappa'][w]); intra = np.array([J[i] for i, (a, c) in enumerate(e) if a != 0])
    return {'k': k, 'b_h': float(b[0]), 'delta': float(b[0] - p['pi'][w]/2), 'sum_abs_kappa': float(np.abs(kap).sum()),
            'max_abs_kappa': float(np.abs(kap).max()), 'max_abs_leaf_bias': float(np.abs(b[1:]).max()),
            'mean_abs_leaf_bias': float(np.abs(b[1:]).mean()), 'max_abs_intra_J': float(np.abs(intra).max()),
            'mean_abs_intra_J': float(np.abs(intra).mean()),
            # max |field on h| from leaves: 2*k*sum|kappa| is the max log-odds swing of h's conditional
            'h_cond_logodds_swing': float(2*k*np.abs(kap).sum())}


def exact_autocorr(b, edges, J, k, max_sweeps, tol=1e-6):
    n = len(b); st = 2*((np.arange(1 << n)[:, None] >> np.arange(n)) & 1) - 1
    lw = R.log_weight(st.astype(np.float64), b, edges, J); pi = np.exp(lw - lw.max()); pi /= pi.sum()
    shape = (2,)*n; pi = pi.reshape(shape); h = st[:, 0].astype(np.float64).reshape(shape)
    ax = lambda blk: tuple(n - 1 - i for i in blk)                       # node i <-> axis n-1-i (C-order bits)
    blocks = [ax(blk) for blk in R.coloring(k)]; dens = [pi.sum(a, keepdims=True) for a in blocks]

    def sweep(f):                                                        # K f = P0 P1 ... P6 f  (block 0 updated first)
        for a, d in zip(reversed(blocks), reversed(dens)):
            f = (pi*f).sum(a, keepdims=True)/d
        return f
    m = float((pi*h).sum()); var = 1 - m*m; g = h; c = []
    for t in range(max_sweeps):
        g = sweep(g); c.append(float(((pi*h*g).sum() - m*m)/var))
        if abs(c[-1]) < tol:
            break
    c = np.array(c); T = len(c); tail = 0.; lam = None
    if abs(c[-1]) >= tol and T >= 20:                                    # geometric tail extrapolation
        lam = float((c[-1]/c[T//2 - 1])**(1/(T - T//2))); tail = c[-1]*lam/(1 - lam) if lam < 1 else float('inf')
    tau_sweep = 1 + 2*(c.sum() + tail)
    c2 = c[1::2]; tail2 = (c[-1]*lam**2/(1 - lam**2) if lam is not None and lam < 1 else (float('inf') if lam else 0.))
    tau_sample = 1 + 2*(c2.sum() + tail2)                                # samples every 2 sweeps
    return {'r_exact': (1 + m)/2, 'p_flip_per_sweep': float((1 - (c[0]*var + m*m))/2), 'rho1': float(c[0]),
            'rho_last': float(c[-1]), 'n_sweeps_computed': T, 'lambda_tail': lam, 'relax_time_sweeps': (1/(1 - lam) if lam and lam < 1 else None),
            'tau_int_sweeps': float(tau_sweep), 'tau_int_samples': float(tau_sample), 'pred_ess_frozen': float(32*2000/tau_sample)}


def sample_raw(b, e, J, key, nw, ns, sps):
    from thrml import SamplingSchedule, sample_states
    from thrml.models import IsingSamplingProgram, hinton_init
    model, nodes, blocks = R.thrml_model(b, e, J); prog = IsingSamplingProgram(model, blocks, [])
    sched = SamplingSchedule(n_warmup=nw, n_samples=ns, steps_per_sample=sps)
    ki, kr = jax.random.split(key); init = hinton_init(ki, model, blocks, (R.C,))
    run = jax.jit(jax.vmap(lambda i, k: sample_states(k, prog, sched, i, [], [blocks[0]])))
    x = np.asarray(run(init, jax.random.split(kr, R.C))[0][..., 0]).astype(np.float64)
    return x, np.asarray(init[0][:, 0])


def flips(x):
    f = (np.diff(x, axis=1) != 0).sum(1); return {'flips_per_chain_median': float(np.median(f)), 'chains_never_flip': int((f == 0).sum()),
                                                'mean_flip_rate_per_sample': float(f.sum()/(x.shape[0]*(x.shape[1] - 1)))}


t0 = time.monotonic(); pt, wt = R.toy(); f, P, sc, logZ = R.classical(pt)
# ---- D1/D2 toy
OUT['toy'] = []
for i, (w, cues) in enumerate(wt):
    b, e, J = R.mapping(pt, logZ, w, cues); row = {'i': i, 'w': w, 'cues': cues, **couplings(pt, logZ, w, cues)}
    ts = time.monotonic(); row['exact_mix'] = exact_autocorr(b, e, J, len(cues), 40000 if len(cues) == 2 else 1500); row['exact_mix_sec'] = time.monotonic() - ts
    OUT['toy'].append(row); print(json.dumps(row), flush=True)
# ---- D1/D2 real (k=3 only for D2)
pr, wr, rid = R.real(); fr, Pr, scr, logZr = R.classical(pr); OUT['real'] = []
for i, (w, cues) in enumerate(wr):
    b, e, J = R.mapping(pr, logZr, w, cues); row = {'i': i, 'w': w, 'cues': cues, **couplings(pr, logZr, w, cues)}
    if len(cues) <= 3:
        row['exact_mix'] = exact_autocorr(b, e, J, len(cues), 1500)
    OUT['real'].append(row); print(json.dumps(row), flush=True)
print('t', time.monotonic() - t0, flush=True)
# ---- D3 THRML rerun toy, fresh key, frozen schedule
key = jax.random.key(2311); OUT['thrml_toy_flips'] = []
for i, (w, cues) in enumerate(wt):
    key, k1 = jax.random.split(key); b, e, J = R.mapping(pt, logZ, w, cues); x, h0 = sample_raw(b, e, J, k1, 1000, 2000, 2)
    st = R.chain_stats(x); row = {'i': i, **st, **flips(x), 'init_h_plus_frac': float(h0.mean()), 'r_exact': R.exact_posterior(f, P, w, cues)}
    OUT['thrml_toy_flips'].append(row); print(json.dumps(row), flush=True)
print('t', time.monotonic() - t0, flush=True)
# ---- D4 dose-response on toy window 4 (k=3)
w, cues = wt[4]; OUT['dose'] = []
for s in (0.25, 0.5):
    ps = dict(pt); ps['kappa'] = s*pt['kappa']; _, _, _, lZs = R.classical(ps); b, e, J = R.mapping(ps, lZs, w, cues)
    key, k1 = jax.random.split(key); x, _ = sample_raw(b, e, J, k1, 1000, 2000, 2); st = R.chain_stats(x); ex = R.brute_posterior(b, e, J)
    row = {'scale': s, 'brute': ex, **st, 'z': (st['mean'] - ex)/st['se'] if st['se'] > 0 else 0., **flips(x),
           'exact_mix': exact_autocorr(b, e, J, 3, 1500)}
    OUT['dose'].append(row); print(json.dumps(row), flush=True)
print('t', time.monotonic() - t0, flush=True)
# ---- D5 long run on toy window 1 (k=2): 1000 warmup + 20000 samples x 5 sweeps = 101k sweeps
w, cues = wt[1]; b, e, J = R.mapping(pt, logZ, w, cues); key, k1 = jax.random.split(key)
x, _ = sample_raw(b, e, J, k1, 1000, 20000, 5); st = R.chain_stats(x)
OUT['long_toy1'] = {**st, 'z': (st['mean'] - R.exact_posterior(f, P, w, cues))/st['se'], **flips(x), 'r_exact': R.exact_posterior(f, P, w, cues),
                    'sweeps_per_chain': 1000 + 20000*5}
print(json.dumps(OUT['long_toy1']), flush=True)
OUT['seconds'] = time.monotonic() - t0; OUT['real_checkpoint_run'] = rid
Path(sys.argv[1]).write_text(json.dumps(OUT, indent=1, default=float)); print('done', OUT['seconds'])
