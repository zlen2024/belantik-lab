"""P40 critic diagnostic (exploratory; never re-decides the frozen P40 verdict).
Rebuild the seed-17 hybrid trajectory locally from the recorded gadget posterior means (.p40_results.json), check the stored
oracles, and save theta at the start of steps t = 5 and t = 6 to .p40_critic_theta.npz. Reads pw4_* only (run_p38 load_pw4/make_pw2).
"""
from pathlib import Path
import json, sys, time
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import run_p38 as Q, run_p40 as P
from scripts.run_p38b import load_theta

SEED = 17; SAVE_T = (5, 6)


def main():
    t0 = time.monotonic(); res = json.loads((ROOT/'.p40_results.json').read_text())
    rows = [r for r in res['rows'] if r['seed'] == SEED]
    D, dinfo = Q.load_pw4(); d, _ = Q.make_pw2(D); ntr = len(d['train_center']); host = Q.Host()
    th, sha = load_theta(f'IB2_{SEED}_start'); opt, _, st = P.restored_state(host, SEED, d['train_center'], d['train_cues']); Pm = host.P(th)
    out, report = {}, {'keys_read': dinfo['keys_read'], 'theta_sha': sha, 'oracle_max_abs_diff': {}}
    for t in range(max(SAVE_T) + 1):
        _, ws, us = P.batch_rows(d, ntr, SEED, t); rr = sorted([r for r in rows if r['t'] == t], key=lambda r: r['post'])
        r_ex = host.r_exact(Pm, ws, us); orc = np.array([r['oracle'] for r in rr])
        assert all(int(r['w']) == int(w) for r, w in zip(rr, ws)), 'window mismatch'
        report['oracle_max_abs_diff'][t] = float(np.abs(r_ex - orc).max())
        if t in SAVE_T:
            for k, v in Pm.items():
                out[f't{t}__{k}'] = np.asarray(v, np.float64)
        rh = np.array([r['mean'] for r in rr]); g = host.grad(Pm, ws, us, rh, Q.coef(P.B))
        u, st = opt.update(g, st, Pm); Pm = host.optax.apply_updates(Pm, u)
    np.savez(ROOT/'.p40_critic_theta.npz', **out); report['seconds'] = time.monotonic() - t0
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
