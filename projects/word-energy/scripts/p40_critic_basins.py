"""P40 critic diagnostic (exploratory): exact basin decomposition of the t5 window (w 150) by the 6-leaf cluster of cue 1716.
Basin A = cluster overlap with A* = argmax p(cluster | h=-1) >= 0, basin B otherwise. Reports exact basin mass, r(h=+1 | basin)
and the per-distance minimum energy profile from A* to -A* (single-flip barrier lower bound), for S and S\1 at every kappa rung."""
from pathlib import Path
import json, sys
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import run_r5_thrml as R, run_r5b_pt as B, run_z1g as Z
from scripts.p40_critic_landscape import theta

def basins(b, e, J, k, pos):
    S, lw = Z.logical_logweights(b, e, J, k, False); p = np.exp(lw - lw.max()); p /= p.sum()
    cl = S[:, 1 + 6*pos:1 + 6*pos + 6]; hS = S[:, 0]
    Astar = cl[np.argmax(np.where(hS < 0, p, 0))]; ov = cl@Astar; A = ov >= 0
    out = {'A_star': Astar.astype(int).tolist(), 'mass_B': float(p[~A].sum()),
           'r_given_A': float(p[A & (hS > 0)].sum()/p[A].sum()), 'r_given_B': float(p[~A & (hS > 0)].sum()/max(p[~A].sum(), 1e-300))}
    # minimum energy (-lw) at each Hamming distance m of the cue cluster from A*, other spins free
    dist = ((6 - ov)/2).astype(int); E = -(lw - lw.max())
    out['min_E_by_dist'] = [round(float(E[dist == m].min()), 2) for m in range(7)]
    return out


def run(t, W, CUE, other):
    p = theta(t); res = {}
    for name, cues in (('S', [other, CUE]), ('S\1', [CUE])):
        pos = cues.index(CUE)
        res[name] = [{'kappa_scale': s, **basins(b, e, J, len(cues), pos)} for s, (b, e, J, _) in zip(B.LADDER, B.ladder(p, W, cues))]
    return res


if __name__ == '__main__':
    print(json.dumps({'t5_w150_c1716': run(5, 150, 1716, 53), 't6_w444_c1285': run(6, 444, 1285, 56)}, indent=1))
