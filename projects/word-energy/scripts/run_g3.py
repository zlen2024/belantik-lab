"""Pindaan 37 / G3 (spec frozen in commit 421eac9): exact vs IID-oracle vs gadget-PT gradient on one fixed synthetic minibatch.
Host-side pieces (Jacobians, gradient assembly, MCSE propagation, Adam, decision); Modal driver: scripts/modal_g3.py.

Minibatch loss L = mean_i mean_j (A_{S_i \\ j} - A_{S_i}), k = 2.  With r = r(h = +1) and G_S = [grad f_S(+1); grad f_S(-1)]:
  g = (1/B) sum_i [ (1/2) sum_{j=1,2} (r_ij G_ij[0] + (1 - r_ij) G_ij[1]) - (r_i0 G_i0[0] + (1 - r_i0) G_i0[1]) ]
so g_hat - g = sum_{ij} c_j (r_hat_ij - r_ij) D_ij, D = G[0] - G[1], c_0 = -1/B, c_1 = c_2 = 1/(2B) (Lean theory/G3Linear.lean).
"""
from pathlib import Path
import math, sys
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import g23_common as C

LR, T, SEEDS, N_DIR, NORM_FLOOR, COS_MIN, Z_MAX = 1e-2, 5, (1, 2, 3), 5, 1e-3, 0.9, 4.0
PH_AUDIT, PH_TRAJ = 1, 2


class Host:
    def __init__(self, mb):
        from scripts import run_g1 as G1
        self.G1 = G1; self.jax, self.jnp, self.F, _, self.fvec = G1.funcs(); self.mb = mb; jax = self.jax
        self._jac = jax.jit(jax.jacrev(self.fvec), static_argnums=(1, 2)); self._f = jax.jit(self.fvec, static_argnums=(1, 2))
        self.keys = None

    def to_jax(self, p):
        return self.G1.as_jax(self.jnp, p)

    def flat(self, P):
        return self.G1.tree_flat(P)

    def unflat(self, P, v):
        out, i = {}, 0
        for k in sorted(P):
            s = np.shape(P[k]); n = int(np.prod(s)); out[k] = self.jnp.asarray(np.asarray(v[i:i + n]).reshape(s)); i += n
        return out

    def jacs(self, P):
        """[[G_S (2, dim) for S in subsets] per window] and exact r(h=+1) per posterior (48,)."""
        Gs, r = [], []
        for w, cues in self.mb:
            row = []
            for S in C.subsets(cues):
                J = self._jac(P, w, tuple(S)); row.append(np.stack([self.flat({k: v[z] for k, v in J.items()}) for z in range(2)]))
                f = np.asarray(self._f(P, w, tuple(S))); e = np.exp(f - f.max()); r.append(float(e[0]/e.sum()))
            Gs.append(row)
        return Gs, np.array(r)

    def loss(self, P):
        """exact minibatch loss via log-sum-exp of f (equals IB2 F['loss'] for all-k=2 windows)."""
        tot = 0.
        for w, cues in self.mb:
            A = [float(np.logaddexp(*np.asarray(self._f(P, w, tuple(S))))) for S in C.subsets(cues)]; tot += .5*(A[1] + A[2]) - A[0]
        return tot/len(self.mb)

    def loss_ib2(self, P):
        u = np.full((len(self.mb), 4), -1)
        for i, (_, c) in enumerate(self.mb):
            u[i, :2] = c
        return float(self.F['loss'](P, self.jnp.asarray([w for w, _ in self.mb]), self.jnp.asarray(u)))

    def grad_autodiff(self, P):
        u = np.full((len(self.mb), 4), -1)
        for i, (_, c) in enumerate(self.mb):
            u[i, :2] = c
        ws = self.jnp.asarray([w for w, _ in self.mb]); g = self.jax.grad(lambda q: self.F['loss'](q, ws, self.jnp.asarray(u)))(P)
        return self.flat(g)


def coef(B):
    return np.array([-1./B, .5/B, .5/B])


def assemble(Gs, r):
    """minibatch gradient from posteriors r (48,) = r(h=+1) per (window, subset)."""
    B = len(Gs); c = coef(B); g = 0.
    for i, row in enumerate(Gs):
        for j, G in enumerate(row):
            q = r[3*i + j]; g = g + c[j]*(q*G[0] + (1 - q)*G[1])
    return g


def mcse_dir(Gs, se, d):
    B = len(Gs); c = coef(B); v = 0.
    for i, row in enumerate(Gs):
        for j, G in enumerate(row):
            v += (c[j]*se[3*i + j]*float((G[0] - G[1])@d))**2
    return math.sqrt(v)


def directions(dim):
    rng = np.random.default_rng(np.random.SeedSequence([37, 99])); D = rng.normal(size=(N_DIR, dim)); return D/np.linalg.norm(D, axis=1, keepdims=True)


def iid_post(r, seed, phase, t):
    rng = np.random.default_rng(np.random.SeedSequence([37, 9, seed, phase, t])); rh = rng.binomial(C.M_IID, r)/C.M_IID
    return rh, np.sqrt(r*(1 - r)/C.M_IID)


def audit_row(Gs, r_exact, r_hat, se, dirs):
    g = assemble(Gs, r_exact); gh = assemble(Gs, r_hat); ng = float(np.linalg.norm(g)); err = gh - g
    ds = ([g/ng] if ng > 0 else []) + list(dirs); zd = []
    for d in ds:
        m = mcse_dir(Gs, se, d); zd.append(float(err@d)/m if m > 0 else float('nan'))
    cos = float(gh@g/(np.linalg.norm(gh)*ng)) if ng > 0 and np.linalg.norm(gh) > 0 else float('nan')
    return {'g_norm': ng, 'z_d': zd, 'cos': cos, 'rel_err': float(np.linalg.norm(err))/max(ng, NORM_FLOOR)}


def adam():
    import optax
    return optax.adam(LR)


def adam_step(host, opt, state, P, gflat):
    import optax
    gt = host.unflat(P, gflat); upd, state = opt.update(gt, state, P); return optax.apply_updates(P, upd), state


def rows_ok(rows, expected):
    keys = [(r['phase'], r['seed'], r['t'], r['post']) for r in rows]
    if len(keys) != len(set(keys)) or set(keys) != set(expected):
        return False
    return all(all(np.isfinite(r[k]) for k in ('z', 'mean', 'se', 'rhat', 'ess')) and r['se'] > 0 for r in rows)


def expected_keys():
    return [(PH_AUDIT, 1, t, pi) for t in range(T + 1) for pi in range(3*C.B_MB)] + [(PH_TRAJ, s, t, pi) for s in SEEDS for t in range(T) for pi in range(3*C.B_MB)]


def learning_ok(L0, dL_exact, dL_gad, dL_iid):
    tol = .1*abs(dL_exact) + 3*float(np.std(dL_iid, ddof=1)); per = {s: bool((L0 + d) < L0 and abs(d - dL_exact) <= tol) for s, d in dL_gad.items()}
    return all(per.values()), per, tol


def decide(g2_pass, lean_ok, integrity, dL_exact, cost_ok, rows, audits, learn_pass):
    if not (g2_pass and lean_ok and integrity and cost_ok) or not dL_exact < 0:
        return 'g3_invalid'
    if any(not r['converged'] for r in rows):
        return 'g3_mixing_fail'
    if any(abs(r['z']) > Z_MAX for r in rows) or any(not np.isfinite(z) or abs(z) > Z_MAX for a in audits for z in a['z_d']):
        return 'g3_bias'
    if not learn_pass:
        return 'g3_learning_fail'
    if any(a['g_norm'] >= NORM_FLOOR and not (a['cos'] >= COS_MIN) for a in audits):
        return 'g3_noisy'
    return 'g3_pass'
