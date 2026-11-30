"""P41 critic: summarise .p41_critic_runs.jsonl (exploratory). -> .p41_critic_summary.json"""
from pathlib import Path
import json, math
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
POS = {1: 1, 2: 0, 3: 1}


def main():
    rows = [json.loads(l) for l in (ROOT/'.p41_critic_runs.jsonl').read_text().splitlines() if l.strip()]
    replay = [r for r in rows if r.get('base') == 41]
    model = json.loads((ROOT/'.p41_critic_model.json').read_text()); out = {}
    for tg in (1, 2, 3):
        for arm in ('E', 'D'):
            rr = [r for r in rows if r['target'] == tg and r['arm'] == arm and r.get('base', 4141) == 4141]
            if not rr:
                continue
            q = POS[tg]; orc = rr[0]['oracle']; est = np.array([r['mean'] for r in rr]); z = np.array([r['z'] for r in rr])
            nB = np.array([r['chains_ever_B_cold'][q] for r in rr]); fB = np.array([r['fracB_cold'][q] for r in rr])
            cr = np.array([r['crossings_total'][q] for r in rr]); crr = np.array([r['crossings_by_rung'][q] for r in rr])
            init_rep = np.array([sum(r['init_B_replicas_by_rung'][q]) for r in rr])
            mB = model[f'T{tg}']['rungs'][0][f'pos{q}']['mass_B']; rA = model[f'T{tg}']['rungs'][0][f'pos{q}']['r_A']
            d = {'n': len(rr), 'oracle': orc, 'mean_est_minus_oracle': float(est.mean() - orc), 'sd_est': float(est.std(ddof=1)),
                 't_mean_est': float((est.mean() - orc)/(est.std(ddof=1)/math.sqrt(len(rr)))), 'mean_reported_se': float(np.mean([r['se'] for r in rr])),
                 'sd_est_over_mean_se': float(est.std(ddof=1)/np.mean([r['se'] for r in rr])),
                 'mean_z': float(z.mean()), 'sd_z': float(z.std(ddof=1)), 'frac_abs_z_gt_4': float((np.abs(z) > 4).mean()),
                 'z_quantiles_5_25_50_75_95': np.quantile(z, [.05, .25, .5, .75, .95]).round(3).tolist(),
                 'frac_keys_no_B_cold': float((nB == 0).mean()), 'mean_fracB_cold': float(fB.mean()), 'mass_B': mB,
                 'mean_z_no_B': float(z[nB == 0].mean()) if (nB == 0).any() else None, 'mean_est_no_B': float(est[nB == 0].mean()) if (nB == 0).any() else None, 'r_A': rA,
                 'mean_z_with_B': float(z[nB > 0].mean()) if (nB > 0).any() else None,
                 'crossings_target_cluster_total': int(cr.sum()), 'crossings_by_rung_sum': crr.sum(0).tolist(), 'keys_zero_crossings': int((cr == 0).sum()),
                 'crossings_after_warm_total': int(sum(r['crossings_after_warm'][q] for r in rr)),
                 'init_B_replicas_mean': float(init_rep.mean()), 'B_replicas_end_mean': float(np.mean([r['replicas_B_at_end'][q] for r in rr])),
                 'other_cluster': None}
            if len(rr[0]['fracB_cold']) == 2:
                o = 1 - q; d['other_cluster'] = {'crossings_total_mean_per_run': float(np.mean([r['crossings_total'][o] for r in rr])),
                                                 'mean_fracB_cold': float(np.mean([r['fracB_cold'][o] for r in rr])), 'mass_B': model[f'T{tg}']['rungs'][0][f'pos{o}']['mass_B']}
            # occupancy-explained estimate: pred = sum over basin components of (cold occupancy x exact conditional r)
            r0 = model[f'T{tg}']['rungs'][0]
            if len(rr[0]['fracB_cold']) == 2:
                f0 = np.array([r['fracB_cold'][0] for r in rr]); f1 = np.array([r['fracB_cold'][1] for r in rr])
                pred = (1 - f0 - f1)*r0['joint_B00_B10']['r'] + f1*r0['joint_B00_B11']['r'] + f0*r0['joint_B01_B10']['r']
            else:
                f1 = fB; pred = (1 - f1)*rA + f1*r0[f'pos{q}']['r_B']
            se = np.array([r['se'] for r in rr]); zr = (est - pred)/se
            d['residual_z_given_occupancy'] = {'mean': float(zr.mean()), 'sd': float(zr.std(ddof=1)), 'max_abs': float(np.abs(zr).max()),
                                               'z_raw_vs_residual_for_no_B_keys': [[round(float(a), 2), round(float(b), 2)] for a, b, n in zip(z, zr, nB) if n == 0][:12]}
            if arm == 'D':
                d['fracB_all_replicas_t0_t10_t50_t200'] = np.mean([r['fracB_all_replicas_t0_t10_t50_t200'] for r in rr], 0)[:, q].round(4).tolist()
                d['fracB_cold_by_block'] = np.mean([r['fracB_cold_by_block'] for r in rr], 0)[:, q].round(4).tolist()
            out[f'T{tg}{arm}'] = d
            print(f'T{tg}{arm}', json.dumps(d))
    for r in replay:
        m0 = model[f"T{r['target']}"]['rungs'][0]
        if len(r['fracB_cold']) == 2:
            f0, f1 = r['fracB_cold']; pred = (1 - f0 - f1)*m0['joint_B00_B10']['r'] + f1*m0['joint_B00_B11']['r'] + f0*m0['joint_B01_B10']['r']
        else:
            f1 = r['fracB_cold'][0]; pred = (1 - f1)*m0['pos0']['r_A'] + f1*m0['pos0']['r_B']
        d = {'target': r['target'], 'arm': r['arm'], 'k': r['k'], 'mean': r['mean'], 'se': r['se'], 'z': r['z'], 'fracB_cold': r['fracB_cold'], 'chains_ever_B_cold': r['chains_ever_B_cold'],
             'crossings_total': r['crossings_total'], 'init_B_replicas_by_rung': r['init_B_replicas_by_rung'], 'pred_from_occupancy': float(pred), 'residual_z': float((r['mean'] - pred)/r['se'])}
        out.setdefault('replay_p41_keys', []).append(d); print('REPLAY', json.dumps(d))
    (ROOT/'.p41_critic_summary.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
