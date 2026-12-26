"""DEV (panel C, already open): the sentence shifts the fields directly. h_eff = h + lam*g. Exact scores; two rows are the THRML-sampled DEV rows, the single row is trained exactly.  python shift_dev.py SEED"""
import sys; from core import *; sd = int(sys.argv[1]); P = Panel("dev"); pid = P.pid; K = 1.25; E = table("reads", K, sd); lab = P.clusters(sd); H2 = (np.load(RUN / f"rows_dev_rows_K1.25_s{sd}.npy") * LSB).reshape(P.NP, 2, 48); H1 = exact(job(P, P.base, sd), E, K)
mE = E.mean(0); rn = np.linalg.norm(E[P.fit] - mE, axis=1).mean(); Gt = pool(E, P.ctx); mu = Gt.mean(0); cs = n(P.cm(Gt, lab) - mu) * rn; gx = lambda w: (n(pool(E, w) - mu) * rn).astype(np.float32); JE = E[P.cand]; g, gf = gx(P.CW), gx(P.FW); lch = lambda x: np.log(np.cosh(x)).sum(-1)
sel = lambda g: (lambda l: l - lse(l))(np.stack([ev(cs[pid, k], 2 * g, K) for k in (0, 1)])); nat = lambda g, l: (lambda q: q - lse(q))(np.stack([lch(H2[pid, k] + l * g) - lch(H2[pid, k]) for k in (0, 1)]))
LAM, SC = (.125, .25, .5, 1., 2.), (.35, .7, 1.); out = {}
def grid(f): return {(l, s): f(l, s) for l in LAM for s in SC}
S1 = lambda g: grid(lambda l, s: ev((s * (H1[pid] + l * g))[:, None], JE, K)); two = lambda g, w: grid(lambda l, s: lse(w(g, l)[:, :, None] + np.stack([ev((s * (H2[pid, k] + l * g))[:, None], JE, K) for k in (0, 1)])))
D_ = {"one row": lambda g: {s: ev((s * H1[pid])[:, None], JE, K) for s in SC}, "context only": lambda g: {s: ev((s * g)[:, None], JE, K) for s in SC}, "two rows, host picks": lambda g: {s: lse(sel(g)[:, :, None] + np.stack([ev((s * H2[pid, k])[:, None], JE, K) for k in (0, 1)])) for s in SC},
      "shift, one row": S1, "two rows + shift, host picks": lambda g: two(g, lambda g, l: sel(g)), "two rows + shift, natural weight": lambda g: two(g, nat), "two rows + shift, equal weight": lambda g: two(g, lambda g, l: np.full((2, len(g)), -np.log(2)))}
for k, f in D_.items():
    G = {q: P.per(v) for q, v in f(g).items()}; x = P.cross(G); b = max(G, key=lambda q: G[q][P.has].mean()); F = f(gf)[b]; w = np.where(P.fok[:, None] > 0, F, 0.); far = P.per(w)[P.has].mean(0)
    out[k] = x; print(f"seed {sd} {k:34s} M {x.mean():.3f} SENSE {x[:, 0].mean():.3f} TOPIC {x[:, 1].mean():.3f} best {b} | far SENSE {far[0]:.3f}  {time.time() - t0:.0f}s", flush=True)
np.savez(RUN / f"shift_dev_s{sd}.npz", **out)
