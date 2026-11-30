"""P40 critic diagnostic (exploratory, local CPU only): rerun single hard-window gadget posteriors (same pt_state PT, kappa ladder,
C = 32, warm 200) with longer N_SEG and new keys key(4040) folded with (tag, n, rep); theta from .p40_critic_theta.npz.
  python scripts/p40_critic_rerun.py <t> <w> <c1>[,<c2>] <n_seg> <rep> [warm]
Appends one JSON line to .p40_critic_rerun.jsonl. Never re-decides the frozen P40 verdict.
"""
from pathlib import Path
import json, sys, time
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import run_r5_thrml as R, run_r5b_pt as B, run_z1gpt as G
from scripts.p40_critic_landscape import theta


def main(t, w, cues, n, rep, warm=200):
    jax, _, _ = R._imports(); t0 = time.monotonic(); p = theta(t)
    key = jax.random.key(4040)
    for x in (t, w, *cues, n, rep):
        key = jax.random.fold_in(key, x)
    rng = np.random.default_rng(np.random.SeedSequence([4040, t, w, *cues, n, rep]))
    x, extra = G.pt_gadget(G.gadget_ladder(p, w, cues), len(cues), key, rng, 'state', warm, n)
    f, P, _, _ = R.classical(p); ex = R.exact_posterior(f, P, w, cues); st = B.stats_fc(x); z = G.score_z(st, ex)
    cm = x.mean(1); enc = 'pm1' if x.min() < 0 else '01'
    out = {'t': t, 'w': w, 'cues': cues, 'n_seg': n, 'warm': warm, 'rep': rep, 'oracle': ex, **st, 'z': z, 'tau': x.size/st['ess'] if st['ess'] > 0 else None,
           'converged': G.converged(st, z), 'encoding': enc, 'first_half_mean': float(x[:, :n//2].mean()), 'second_half_mean': float(x[:, n//2:].mean()),
           'chain_means_quantiles': np.quantile(cm, [0, .1, .25, .5, .75, .9, 1]).round(3).tolist(), 'acceptance_per_edge': extra['acceptance_per_edge'],
           'mean_round_trips': float(np.mean(extra['round_trips_per_chain'])), 'seconds': time.monotonic() - t0}
    with open(ROOT/'.p40_critic_rerun.jsonl', 'a') as fh:
        fh.write(json.dumps(out) + '\n')
    print(json.dumps(out))


if __name__ == '__main__':
    a = sys.argv[1:]
    main(int(a[0]), int(a[1]), [int(c) for c in a[2].split(',')], int(a[3]), int(a[4]), int(a[5]) if len(a) > 5 else 200)
