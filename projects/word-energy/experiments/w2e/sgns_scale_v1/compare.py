"""Round 1: structure, exactness, mixing and Z1 placement of each candidate. No corpus. python compare.py"""
import json
from pathlib import Path
import numpy as np
import graphs as G

HERE = Path(__file__).resolve().parent
J = .5; T = np.tanh(J)
A, C_P = .85, .75
lc = lambda x: np.logaddexp(x, -x) - np.log(2)
K_ = lambda c: (lc(c + 2 * A) + lc(c - 2 * A) - 2 * lc(c)) / 2
C_ = lambda c: (lc(c + 2 * A) + lc(c - 2 * A) + 2 * lc(c)) / 2
from scipy.optimize import brentq
c_m = brentq(lambda c: K_(c) - (K_(C_P) - J), C_P, 60)
Q = dict(al=A, ay=(C_P - c_m) / 2, a0=(C_P + c_m) / 2, e=.5 * np.arccosh(np.exp(2 * (K_(C_P) - J))), yb=-(C_(C_P) - C_(c_m)) / 2)


def ring_exact(R, K):
    """P(all-copy y readout y0=+1) for a ring of M copies with per-copy odds R (scaled to stay finite)."""
    P = np.eye(2); W = np.exp(K * np.array([[1., -1.], [-1., 1.]]) - K)
    for r in R:
        P = P @ np.diag([r, 1.]) @ W; P /= P.max()
    if len(R) == 2:
        W2 = np.exp(K * np.array([1., -1.]) - K); a = R[0] * R[1]; off = R[0] * W2[1] + R[1] * W2[1]
        return (a + R[0] * W2[1]) / (a + R[0] * W2[1] + R[1] * W2[1] + 1)
    return P[0, 0] / np.trace(P)


def tau_int(x):             # x: (sweeps, chains)
    z = x - x.mean(); v = (z * z).mean(); tau = 1.
    for l in range(1, len(x) // 3):
        r = (z[l:] * z[:-l]).mean() / v
        if r < .03:
            break
        tau += 2 * r
    return float(tau)


def ring_sim(h, g, c, K, sweeps=1500, chains=200, seed=1):
    rng = np.random.default_rng(seed); D = len(h); M = D // c; copy = np.arange(D) // c; even = np.arange(M) % 2 == 0
    sp = lambda f: np.where(rng.random(f.shape) < 1 / (1 + np.exp(-2 * f)), 1., -1.)
    y = np.repeat(np.where(rng.random((chains, 1)) < .5, 1., -1.), M, 1)
    s, t = sp(np.tile(h, (chains, 1))), sp(np.tile(g, (chains, 1))); a = b = k = s * 0; Y = []
    base = c * (-.5 * np.log(np.cosh(J)) + Q["yb"])
    for _ in range(sweeps):
        for e in (even, ~even):
            ed = e[copy]; yd = y[:, copy]
            a = np.where(ed, sp(Q["al"] * (s + t) + Q["ay"] * yd + Q["a0"]), a); b = np.where(ed, sp(Q["al"] * (s + t) - Q["ay"] * yd - Q["a0"]), b); k = np.where(ed, sp(Q["e"] * (s - t)), k)
            f = Q["al"] * (a + b); s2, t2 = sp(h + f + Q["e"] * k), sp(g + f - Q["e"] * k)
            field = base + Q["ay"] * (a - b).reshape(chains, M, c).sum(2) + K * (np.roll(y, 1, 1) + np.roll(y, -1, 1))
            y2 = sp(field); s = np.where(ed, s, s2); t = np.where(ed, t, t2); y = np.where(e, y, y2)
        Y.append(y[:, 0].copy())
    Y = np.array(Y)[300:]
    return float((Y > 0).mean()), tau_int(Y)


def consensus():
    rng = np.random.default_rng(0); rows = []
    for c in (1, 7):
        for D in (8, 16, 32, 64):
            if D // c < 2:
                continue
            Dc = D // c * c
            H = rng.normal(0, .7, (200, Dc)); Gm = .3 * H + rng.normal(0, .6, (200, Dc))
            R = (1 + T * np.tanh(H) * np.tanh(Gm)).reshape(200, -1, c).prod(2)
            p = (lambda x: x / (1 + x))(R.prod(1))
            for K in (1., 1.5, 2.):
                pe = np.array([ring_exact(x, K) for x in R]); sim, tau = ring_sim(H[0], Gm[0], c, K)
                rows.append(dict(c=c, D=Dc, K=K, err_mean=float(abs(pe - p).mean()), err_max=float(abs(pe - p).max()), tau=tau, sim=sim, exact=float(pe[0])))
                print(rows[-1], flush=True)
    return rows


def structures():
    out = []
    for D in (8, 16, 64, 256):
        for name, E in (("hub", G.hub(D)), ("ring-y", G.ring_of_y(D)), ("wheel-ring c=4", G.ring_of_y(D, 4)), ("matching", G.matching(D)), ("prism c=4", G.prism(D, 4))):
            out.append(dict(graph=name, D=D, **G.structure(E)))
    return out


def z1():
    out = {}
    for name, E, c in (("matching", G.matching(1), 1), ("prism c=4", G.prism(4, 4), 4), ("prism c=6", G.prism(6, 6), 6)):
        pos = G.place(E)
        if not pos:
            out[name] = None; continue
        rows = []
        for D in (8, 64, 256):
            blocks = -(-D // c)
            cert, _ = G.tile(E, pos, blocks, int(np.ceil(blocks ** .5)), lambda b, n: f"{b}:{n}")
            rows.append(dict(D=D, **cert))
        out[name] = dict(block=pos, tiled=rows)
        print("z1", name, "placed", [(r["D"], r["sites"], r["spans"]) for r in rows], flush=True)
    return out


if __name__ == "__main__":
    out = dict(structure=structures(), z1=z1(), consensus=consensus())
    (HERE / "compare_result.json").write_text(json.dumps(out, indent=1, default=float))
    for r in out["structure"]:
        if r["D"] in (8, 64):
            print(r)
