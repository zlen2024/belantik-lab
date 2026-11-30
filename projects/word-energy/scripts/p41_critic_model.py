"""P41 critic diagnostic (exploratory, post hoc; never re-decides the frozen P41 verdict). Local CPU only, no data beyond the
P40-critic theta (.p40_critic_theta.npz, reconstructed from pw4_* only).
  .venv/Scripts/python scripts/p41_critic_model.py            -> .p41_critic_model.json
(1) exact basin decomposition per rung and per cue cluster for T1/T2/T3 (mass_B, r|A, r|B, also the joint over both clusters);
(2) hinton_init basin split vs exact;
(3) swap fixtures (aux couplings rung-invariant; dE_full == dE_logical) on the T1/T2/T3 ladders;
(4) semi-analytic 'frozen-basin' model of the E-arm estimate: n_B ~ Binomial(32, m) chains in B for the whole run, chain means
    r_B or r_A plus within-basin noise r(1-r)/N; distribution of est, se (sd of chain means / sqrt 32), z, and of the 5-key z-bar.
"""
from pathlib import Path
import json, math, sys
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import run_r5_thrml as R, run_r5b_pt as B, run_z1g as Z, run_z1gpt as G

TARGETS = {1: (5, 150, [53, 1716]), 2: (5, 150, [1716]), 3: (6, 444, [56, 1285])}
POS = {1: 1, 2: 0, 3: 1}
CN, N = 32, 1000


def theta(t):
    d = np.load(ROOT/'.p40_critic_theta.npz'); return {k.split('__')[1]: np.asarray(d[k], np.float64) for k in d.files if k.startswith(f't{t}__')}


def decomp(b, e, J, k):
    S, lw = Z.logical_logweights(b, e, J, k, False); p = np.exp(lw - lw.max()); p /= p.sum(); h = S[:, 0] > 0; out = {'r': float(p[h].sum())}
    lab = {}
    for pos in range(k):
        cl = S[:, 1 + 6*pos:7 + 6*pos]; Astar = cl[np.argmax(np.where(~h, p, 0))]; inB = (cl@Astar) < 0; lab[pos] = inB
        out[f'pos{pos}'] = {'A_star': Astar.astype(int).tolist(), 'mass_B': float(p[inB].sum()), 'r_A': float(p[~inB & h].sum()/p[~inB].sum()),
                            'r_B': float(p[inB & h].sum()/max(p[inB].sum(), 1e-300))}
    if k == 2:
        for a in (False, True):
            for c in (False, True):
                m = (lab[0] == a) & (lab[1] == c); out[f'joint_B0{int(a)}_B1{int(c)}'] = {'mass': float(p[m].sum()), 'r': float(p[m & h].sum()/max(p[m].sum(), 1e-300))}
    return out, S, p


def hinton_split(lad, k, pos, Astar):
    """exact probability that hinton_init (independent sigma(b_i) per unit, b_i the gadget bias of a logical leaf) puts the cluster in B (ov<0),
    on the boundary (ov==0), in A (ov>0); compared with sigma(2 b_i), the true single-spin law of a free spin."""
    bg = lad[0]['gadget'][0]; leaf = bg[1 + 6*pos:7 + 6*pos]; res = {}
    for name, q in (('hinton_sigma_b', 1/(1 + np.exp(-leaf))), ('free_sigma_2b', 1/(1 + np.exp(-2*leaf)))):
        agree = np.where(Astar > 0, q, 1 - q); pr = np.zeros(7); pr[0] = 1.
        for a in agree:  # distribution of number of agreeing leaves
            pr = np.concatenate([pr[:1]*(1 - a), pr[1:]*(1 - a) + pr[:-1]*a])
        res[name] = {'P_B(agree<=2)': float(pr[:3].sum()), 'P_boundary(agree=3)': float(pr[3]), 'P_A(agree>=4)': float(pr[4:].sum()), 'leaf_bias': leaf.round(3).tolist()}
    return res


def frozen_model(m, rA, rB, r, n_draw=400_000, seed=0, tau_w=1.0, comps=None):
    """comps: optional [(mass, r_comp)] multinomial components (T1/T3: joint over both clusters); else two basins (m, rA, rB)."""
    rng = np.random.default_rng(seed)
    if comps is None:
        nB = rng.binomial(CN, m, n_draw); inB = np.arange(CN)[None, :] < nB[:, None]; base = np.where(inB, rB, rA)
    else:
        ms = np.array([c[0] for c in comps]); rs = np.array([c[1] for c in comps]); lab = rng.choice(len(ms), size=(n_draw, CN), p=ms/ms.sum())
        base = rs[lab]; nB = (np.abs(base - rA) > .3).sum(1)   # nB here = chains in the target (high-r) B component
    sdw = np.sqrt(base*(1 - base)*tau_w/N); cm = base + sdw*rng.standard_normal((n_draw, CN))
    est = cm.mean(1); se = cm.std(1, ddof=1)/math.sqrt(CN); z = (est - r)/se
    zb = z[:(n_draw//5)*5].reshape(-1, 5); zbar = zb.mean(1); cal = (np.abs(zbar) <= 3/math.sqrt(5)) & (np.abs(zb).max(1) <= 4)
    analytic = {'P_nB0': (1 - m)**CN, 'est_if_nB0': rA, 'z_if_nB0_approx': (rA - r)/math.sqrt(rA*(1 - rA)*tau_w/(N*CN)),
                'E_est_minus_r': m*rB + (1 - m)*rA - r}
    return {**analytic, 'mc_mean_est_minus_r': float(est.mean() - r), 'mc_sd_est': float(est.std()), 'true_sd_est_over_mean_se': float(est.std()/se.mean()),
            'mean_z': float(z.mean()), 'median_z': float(np.median(z)), 'P_z_lt_-4': float((z < -4).mean()), 'P_abs_z_gt_4': float((np.abs(z) > 4).mean()),
            'z_quantiles_5_25_50_75_95': np.quantile(z, [.05, .25, .5, .75, .95]).round(3).tolist(),
            'P_5key_E_calibrated': float(cal.mean()), 'mean_zbar5': float(zbar.mean()),
            'z_by_nB': {int(n): float(np.median(z[nB == n])) for n in range(4) if (nB == n).any()}, 'P_nB': {int(n): float((nB == n).mean()) for n in range(4)}}


def main():
    out = {}
    for tg, (t, w, S) in TARGETS.items():
        p = theta(t); lad = G.gadget_ladder(p, w, S); k = len(S); pos = POS[tg]
        f, PP, _, _ = R.classical(p); orc = R.exact_posterior(f, PP, w, S)
        rungs = []
        for s, L in enumerate(lad):
            d, _, _ = decomp(*L['logical'], k); rungs.append({'kappa_scale': B.LADDER[s], **d})
        d0 = rungs[0]; c = d0[f'pos{pos}']; Astar = np.array(c['A_star'], float)
        res = {'oracle': orc, 'rungs': rungs, 'hinton': hinton_split(lad, k, pos, Astar),
               'aux_invariance_max': G.aux_invariance(lad, k), 'swap_dE_full_minus_logical_max': G.swap_logical_vs_full(lad, k)}
        res['frozen_model'] = frozen_model(c['mass_B'], c['r_A'], c['r_B'], orc)
        if k == 2:
            comps = [(d0[j]['mass'], d0[j]['r']) for j in ('joint_B00_B10', 'joint_B00_B11', 'joint_B01_B10', 'joint_B01_B11')]
            res['frozen_model_joint'] = frozen_model(c['mass_B'], c['r_A'], c['r_B'], orc, comps=comps)
        # rung-summed expected number of B replicas per chain (E arm init), for the replica-level picture
        res['E_init_expected_B_replicas_per_chain'] = float(sum(r[f'pos{pos}']['mass_B'] for r in rungs))
        out[f'T{tg}'] = res
        print(tg, json.dumps({'oracle': orc, 'mB': c['mass_B'], 'rA': c['r_A'], 'rB': c['r_B'], 'aux': res['aux_invariance_max'], 'swap': res['swap_dE_full_minus_logical_max'],
                              'hinton': {a: v['P_B(agree<=2)'] for a, v in res['hinton'].items()}, 'model': {a: res['frozen_model'][a] for a in ('P_nB0', 'z_if_nB0_approx', 'mean_z', 'P_abs_z_gt_4', 'P_5key_E_calibrated', 'mean_zbar5', 'mc_mean_est_minus_r', 'true_sd_est_over_mean_se')}, 'joint': {a: res.get('frozen_model_joint', {}).get(a) for a in ('mean_z', 'P_abs_z_gt_4', 'P_5key_E_calibrated', 'z_quantiles_5_25_50_75_95', 'mc_mean_est_minus_r')}}), flush=True)
    (ROOT/'.p41_critic_model.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
