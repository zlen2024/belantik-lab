"""Pindaan 38 / P38 (spec frozen in commit f151dc8): hybrid IB2 pilot on WikiText-2 FIT pw2.

Host-side pieces: data (pw4_* keys only), pw2 + split, batched exact posteriors / gradient / directional derivatives with traced
(w, cues), IID arm, decision. Modal driver: scripts/modal_p38.py.

Minibatch loss L = (1/B) sum_i [ (1/2)(A_{S\\1} + A_{S\\2}) - A_S ],  A_S = logsumexp_h f_S(h), k = 2.
Gradient with posteriors r = r(h=+1) held fixed:  g = grad_p sum_n c_n [ r_n f_n(+1) + (1 - r_n) f_n(-1) ],
c = -1/B for S and 1/(2B) for S\\j; the error g_hat - g = sum_n c_n (r_hat_n - r_n) D_n, D_n = grad (f_n(+1) - f_n(-1))
(theory/G3Linear.lean, weighted_sum_diff). MCSE along d: sqrt(sum_n (c_n se_n D_n.d)^2).
"""
from pathlib import Path
import json, math, sys
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))

SPEC = 'f151dc8'; EXPERIMENT = 'word-energy-sense-mechanism-gate'
SEEDS = (17, 29, 43); N_DEV = 10_000; U_START = 500; T = 16; B = 16; LR = 1e-2; M_IID = 1000
WARM, N_SEG = 200, 1000; N_DIR = 5; NORM_FLOOR = 1e-3; COS_MIN = .9
Z_POST, Z_DIR = 4.6, 4.1                    # Bonferroni, overall two-sided alpha 0.01 (2,304 and 240 tests)
ARMS = ('IB2', 'B2', 'B2d6', 'B1w')
COST_CAP = 4.75


# ---------------------------------------------------------------- data (pw4_* keys only)

class KeyGuard:
    """Wraps an NpzFile; records every key read; refuses eval_* (F1)."""
    def __init__(self, z):
        self.z, self.read = z, []

    def __getitem__(self, k):
        if not k.startswith('pw4_'):
            raise PermissionError(f'P38 may read pw4_* keys only, not {k}')
        self.read.append(k); return self.z[k]


def load_pw4():
    from mlflow.tracking import MlflowClient
    from word_energy.tracking import tracking_uri
    from word_energy.text8_development import sha_array
    c = MlflowClient(tracking_uri()); e = c.get_experiment_by_name(EXPERIMENT)
    run = c.search_runs([e.experiment_id], "tags.mlflow.runName = 's1-v4-fixture' and attributes.status = 'FINISHED'", order_by=['start_time DESC'])[0]
    info = json.loads(Path(c.download_artifacts(run.info.run_id, 'fixture.json')).read_text())
    with np.load(c.download_artifacts(run.info.run_id, 'dataset/v4_windows.npz')) as z:
        g = KeyGuard(z); D = {k: np.asarray(g[k]) for k in ('pw4_center', 'pw4_cues')}
    for k, a in D.items():
        if sha_array(a) != info['hashes'][k]:
            raise ValueError(f'{k} hash mismatch')
    return D, {'fixture_run': run.info.run_id, 'keys_read': g.read, 'hashes': {k: info['hashes'][k] for k in D}}


def make_pw2(D):
    """center + first two cue slots, padded to 4 with -1; split SeedSequence([38, 0]): 190k train / 10k dev."""
    from word_energy.text8_development import sha_array
    ce = D['pw4_center'].astype(np.int64); cu = D['pw4_cues'].astype(np.int64)
    assert ((cu[:, :2] >= 0).all()), 'a pw4 window has fewer than 2 cues'
    u = np.full((len(ce), 4), -1, np.int64); u[:, :2] = cu[:, :2]
    perm = np.random.default_rng(np.random.SeedSequence([38, 0])).permutation(len(ce)); dev, tr = np.sort(perm[:N_DEV]), np.sort(perm[N_DEV:])
    out = {'train_center': ce[tr], 'train_cues': u[tr], 'dev_center': ce[dev], 'dev_cues': u[dev]}
    return out, {k: sha_array(v) for k, v in out.items()}


def minibatch(n_train, seed, t):
    return np.sort(np.random.default_rng(np.random.SeedSequence([38, seed, t])).choice(n_train, B, replace=False))


def subsets(c2):
    a, b = int(c2[0]), int(c2[1]); return [[a, b], [b], [a]]        # S, S\1 (= cues[1:]), S\2 (= cues[:1])


def posterior_rows(centers, cues2):
    """per posterior pi = 3i + j: (w, S) with S padded to length 4."""
    ws, us, Ss = [], [], []
    for w, c in zip(centers, cues2):
        for S in subsets(c):
            u = np.full(4, -1, np.int64); u[:len(S)] = S; ws.append(int(w)); us.append(u); Ss.append(S)
    return np.array(ws), np.stack(us), Ss


def coef(n_win):
    return np.tile(np.array([-1./n_win, .5/n_win, .5/n_win]), n_win)


# ---------------------------------------------------------------- batched host (traced w, cues: one compile)

class Host:
    def __init__(self):
        from word_energy import ising_selector_b as IBm
        from word_energy.ising.exact_training import _imports
        jax, jnp, optax = _imports(); self.jax, self.jnp, self.optax = jax, jnp, optax; F = IBm.make_functions(); self.F = F

        def fv(p, ws, us):                                       # (n, 2): f_S(h=+1), f_S(h=-1)
            l, _ = F['cue_logp'](p, ws, us); return F['log_prior'](p, ws) + l.sum(-1)

        def surrogate(p, ws, us, r, c):
            f = fv(p, ws, us); return jnp.sum(c*(r*f[:, 0] + (1 - r)*f[:, 1]))

        def ddir(p, ws, us, d):
            _, t = jax.jvp(lambda q: (lambda f: f[:, 0] - f[:, 1])(fv(q, ws, us)), (p,), (d,)); return t

        self._fv = jax.jit(fv); self._g = jax.jit(jax.grad(surrogate)); self._dd = jax.jit(ddir)
        self._loss = jax.jit(F['loss']); self._gloss = jax.jit(jax.grad(F['loss']))

    def P(self, p):
        return {k: self.jnp.asarray(np.asarray(v, np.float64)) for k, v in p.items()}

    def r_exact(self, P, ws, us):
        f = np.asarray(self._fv(P, self.jnp.asarray(ws), self.jnp.asarray(us))); m = f.max(1, keepdims=True); e = np.exp(f - m)
        return e[:, 0]/e.sum(1)

    def grad(self, P, ws, us, r, c):
        return self._g(P, self.jnp.asarray(ws), self.jnp.asarray(us), self.jnp.asarray(r), self.jnp.asarray(c))

    def ddir(self, P, ws, us, d):
        return np.asarray(self._dd(P, self.jnp.asarray(ws), self.jnp.asarray(us), d))

    def loss(self, P, centers, cues, chunk=2500):
        tot = 0.
        for i in range(0, len(centers), chunk):
            n = len(centers[i:i + chunk]); tot += n*float(self._loss(P, self.jnp.asarray(centers[i:i + chunk]), self.jnp.asarray(cues[i:i + chunk])))
        return tot/len(centers)

    def autodiff(self, P, centers, cues):
        return self._gloss(P, self.jnp.asarray(centers), self.jnp.asarray(cues))


def flat(t):
    return np.concatenate([np.asarray(t[k]).ravel() for k in sorted(t)])


def unflat(like, v, jnp):
    out, i = {}, 0
    for k in sorted(like):
        s = np.shape(like[k]); n = int(np.prod(s)); out[k] = jnp.asarray(np.asarray(v[i:i + n]).reshape(s)); i += n
    return out


def directions(dim):
    rng = np.random.default_rng(np.random.SeedSequence([38, 99])); D = rng.normal(size=(N_DIR, dim)); return D/np.linalg.norm(D, axis=1, keepdims=True)


def iid_post(r, seed, t):
    rng = np.random.default_rng(np.random.SeedSequence([38, 9, seed, t])); return rng.binomial(M_IID, r)/M_IID, np.sqrt(r*(1 - r)/M_IID)


def audit(host, P, ws, us, c, r_ex, r_hat, se, dirs):
    """z_d along g/|g| and the fixed directions; cosine; all from batched host quantities."""
    jnp = host.jnp; g = flat(host.grad(P, ws, us, r_ex, c)); gh = flat(host.grad(P, ws, us, r_hat, c)); ng = float(np.linalg.norm(g)); err = gh - g
    ds = ([g/ng] if ng > 0 else []) + list(dirs); zd = []
    for d in ds:
        Dd = host.ddir(P, ws, us, unflat(P, d, jnp)); m = math.sqrt(float(np.sum((c*se*Dd)**2))); zd.append(float(err@d)/m if m > 0 else float('nan'))
    nh = float(np.linalg.norm(gh)); cos = float(gh@g/(nh*ng)) if ng > 0 and nh > 0 else float('nan')
    return {'g_norm': ng, 'z_d': zd, 'cos': cos, 'rel_err': float(np.linalg.norm(err))/max(ng, NORM_FLOOR)}


# ---------------------------------------------------------------- decision

def expected_keys():
    return [(s, t, pi) for s in SEEDS for t in range(T) for pi in range(3*B)]


def rows_ok(rows):
    keys = [(r['seed'], r['t'], r['post']) for r in rows]
    if len(keys) != len(set(keys)) or set(keys) != set(expected_keys()):
        return False
    return all(all(np.isfinite(r[k]) for k in ('z', 'mean', 'se', 'rhat', 'ess')) and r['se'] > 0 for r in rows)


def learning_ok(dL_ex, dL_hyb, dL_iid):
    """per seed: |dL_hyb - dL_ex| <= .1 |dL_ex| + 3 sd_iid.  Seeds start from different theta_s, so the IID noise scale is
    sd over seeds of the deviations (dL_iid - dL_ex) (fixed before any P38 result; literal sd(dL_iid) also reported)."""
    sd = float(np.std([dL_iid[s] - dL_ex[s] for s in dL_ex], ddof=1)); per, tol = {}, {}
    for s in dL_ex:
        tol[s] = .1*abs(dL_ex[s]) + 3*sd; per[s] = bool(s in dL_hyb and abs(dL_hyb[s] - dL_ex[s]) <= tol[s])
    return all(per.values()) and len(per) == len(SEEDS), per, tol


def decide(fixtures_ok, integrity, cost_ok, dL_ex, rows, audits, learn_pass):
    if not (fixtures_ok and integrity and cost_ok) or not all(v < 0 for v in dL_ex.values()):
        return 'p38_invalid'
    if any(not r['converged'] for r in rows):
        return 'p38_mixing_fail'
    if any(not np.isfinite(r['z']) or abs(r['z']) > Z_POST for r in rows) or any(not np.isfinite(z) or abs(z) > Z_DIR for a in audits for z in a['z_d']):
        return 'p38_bias'
    if not learn_pass:
        return 'p38_learning_fail'
    if any(a['g_norm'] >= NORM_FLOOR and not (a['cos'] >= COS_MIN) for a in audits):
        return 'p38_noisy'
    return 'p38_pass'
