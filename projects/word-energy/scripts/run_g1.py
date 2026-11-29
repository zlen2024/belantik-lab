"""Pindaan 35 / G1 (spec frozen in commit 689cdb0): local exact fixture for the IB2 loss gradient and gadget posteriors.
  .venv/Scripts/python scripts/run_g1.py
"""
from pathlib import Path
import json, math, subprocess, sys, time
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import run_r5_thrml as R, run_z1g as Z
from word_energy import ising_selector_b as IBm
from word_energy.ising.exact_training import _imports

TOL_EX, TOL_FD, Z_MAX, M_IID, N_DIR, H_FD = 1e-10, 1e-7, 4.0, 20000, 5, 1e-5
J_EPS = (0., 1e-8, -1e-8, 1e-3, -1e-3)


def _pad(cues):
    u = np.full((1, 4), -1); u[0, :len(cues)] = cues; return u


def funcs():
    jax, jnp, _ = _imports(); F = IBm.make_functions()

    def loss(p, w, cues):
        return F['loss'](p, jnp.asarray([w]), jnp.asarray(_pad(cues)))

    def fvec(p, w, cues):
        """f_S(h) for z = 0 (h=+1), 1 (h=-1)."""
        if not cues:
            return F['log_prior'](p, jnp.asarray([w]))[0]
        l, _ = F['cue_logp'](p, jnp.asarray([w]), jnp.asarray(_pad(cues))); return F['log_prior'](p, jnp.asarray([w]))[0] + l[0].sum(-1)
    return jax, jnp, F, jax.jit(loss, static_argnums=(1, 2)), fvec


def tree_flat(g):
    return np.concatenate([np.asarray(g[k]).ravel() for k in sorted(g)])


def two_posterior(jax, fvec, p, w, cues, post=None):
    """grad of mean_j (A_{S\\j} - A_S); post(cues) -> r (2,) overrides the exact softmax posterior (e.g. gadget)."""
    def grad_term(S):
        J = jax.jacrev(lambda q: fvec(q, w, S))(p); f = np.asarray(fvec(p, w, S))
        r = np.exp(f - f.max()); r /= r.sum()
        if post is not None:
            r = post(S)
        return sum(r[z]*tree_flat({k: v[z] for k, v in J.items()}) for z in range(2)), r
    gS, rS = grad_term(list(cues)); out = 0.; rl = []
    for j in range(len(cues)):
        gL, rL = grad_term(cues[:j] + cues[j + 1:]); out = out + (gL - gS); rl.append(rL)
    return out/len(cues), rS, rl


def gadget_post(p, w):
    pn = {k: np.asarray(v) for k, v in p.items()}; _, _, _, logZ = R.classical(pn)
    def post(S):
        b, e, J = R.mapping(pn, logZ, w, list(S)); ph = Z.p_h(b, e, J, len(S)); return np.array([ph, 1 - ph])
    return post


def as_jax(jnp, p):
    return {k: jnp.asarray(np.asarray(v, dtype=np.float64)) for k, v in p.items()}


def param_sets():
    from scripts import run_r5c as X
    p0, wins = R.toy(); toyw = [wins[i] for i in (0, 1, 2)]; out = [('toy', p0, toyw)]
    for s in (1, 2):
        rng = np.random.default_rng(np.random.SeedSequence([35, s])); q = {k: np.asarray(v) + .3*rng.normal(size=np.shape(v)) for k, v in p0.items()}
        q['kappa'] = 2*q['kappa']; out.append((f'toy_pert{s}', q, toyw))
    grid, ck = X.build_grid()
    for gi in (0, 38):
        g = grid[gi]; out.append((f'grid{gi}', ck[g['ckpt']]['params'], [(g['center'], list(g['cues']))]))
    return out


def check_window(ctx, p, w, cues, dirs_seed):
    jax, jnp, F, loss, fvec = ctx; P = as_jax(jnp, p); cues = [int(c) for c in cues]
    g_ad = tree_flat(jax.grad(lambda q: loss(q, w, tuple(cues)))(P)); scale = max(1., float(np.abs(g_ad).max()))
    g_tp, rS, rL = two_posterior(jax, fvec, P, w, cues)
    post = gadget_post(P, w); g_gd, rSg, rLg = two_posterior(jax, fvec, P, w, cues, post)
    post_err = max(abs(rS[0] - rSg[0]), *[abs(a[0] - b[0]) for a, b in zip(rL, rLg)])
    # finite differences on random directions
    keys = sorted(P); shapes = [np.shape(P[k]) for k in keys]; sizes = [int(np.prod(s)) for s in shapes]
    def unflat(v):
        out, i = {}, 0
        for k, s, n in zip(keys, shapes, sizes):
            out[k] = jnp.asarray(v[i:i + n].reshape(s)); i += n
        return out
    flat = tree_flat(P); rng = np.random.default_rng(dirs_seed); fd = []
    for _ in range(N_DIR):
        d = rng.normal(size=flat.size); d /= np.linalg.norm(d); exact = float(g_ad@d)
        lp = float(loss(unflat(flat + H_FD*d), w, tuple(cues))); lm = float(loss(unflat(flat - H_FD*d), w, tuple(cues)))
        fd.append(abs((lp - lm)/(2*H_FD) - exact)/max(1., abs(exact)))
    # IID oracle: h ~ r exactly, estimate grad . d
    rng2 = np.random.default_rng(np.random.SeedSequence([35, 7, w, *cues])); zs = []
    gS = jax.jacrev(lambda q: fvec(q, w, cues))(P); GS = np.stack([tree_flat({k: v[z] for k, v in gS.items()}) for z in range(2)])
    GL = []
    for j in range(len(cues)):
        gj = jax.jacrev(lambda q, j=j: fvec(q, w, cues[:j] + cues[j + 1:]))(P); GL.append(np.stack([tree_flat({k: v[z] for k, v in gj.items()}) for z in range(2)]))
    drs = np.random.default_rng(dirs_seed + 1)
    for _ in range(N_DIR):
        d = drs.normal(size=flat.size); d /= np.linalg.norm(d); exact = float(g_ad@d); est = np.zeros(M_IID)
        hS = (rng2.random(M_IID) >= rS[0]).astype(int); est -= (GS@d)[hS]
        for j in range(len(cues)):
            hL = (rng2.random(M_IID) >= rL[j][0]).astype(int); est += (GL[j]@d)[hL]/len(cues)
        se = est.std(ddof=1)/math.sqrt(M_IID); zs.append((est.mean() - exact)/se if se > 0 else float('nan'))
    return {'w': w, 'cues': cues, 'two_post_vs_autodiff': float(np.abs(g_tp - g_ad).max())/scale, 'fd_max_rel': float(max(fd)),
            'gadget_post_err': float(post_err), 'gadget_grad_vs_autodiff': float(np.abs(g_gd - g_ad).max())/scale,
            'iid_z': [float(z) for z in zs], 'grad_inf_norm': scale, 'r_full': float(rS[0])}


def j_eps_checks(ctx):
    jax, jnp, F, loss, fvec = ctx; p0, wins = R.toy(); w, cues = wins[0]; cues = [int(c) for c in cues]; c0 = cues[0]; out = []
    for Jv in J_EPS:
        q = {k: np.array(v, dtype=np.float64, copy=True) for k, v in p0.items()}; q['internal'][c0, 0] = math.atanh(Jv/2); P = as_jax(jnp, q)
        post = gadget_post(P, w); f = np.asarray(fvec(P, w, cues)); r = np.exp(f - f.max()); r /= r.sum(); err = abs(post(cues)[0] - r[0])
        for j in range(len(cues)):
            S = cues[:j] + cues[j + 1:]; fS = np.asarray(fvec(P, w, S)); rr = np.exp(fS - fS.max()); rr /= rr.sum(); err = max(err, abs(post(S)[0] - rr[0]))
        g = float(jax.grad(lambda qq: loss(qq, w, tuple(cues)))(P)['internal'][c0, 0]); h = 1e-6
        def L(x):
            qq = dict(P); qq['internal'] = P['internal'].at[c0, 0].set(x); return float(loss(qq, w, tuple(cues)))
        x0 = float(P['internal'][c0, 0]); fd = (L(x0 + h) - L(x0 - h))/(2*h)
        a = .5*math.acosh(math.exp(2*abs(Jv))); dadJ = (math.exp(2*abs(Jv))/(2*math.sqrt(math.exp(4*abs(Jv)) - 1))) if Jv != 0 else float('inf')
        out.append({'J': Jv, 'gadget_post_err': float(err), 'fd_rel': abs(fd - g)/max(1., abs(g)), 'a': a, 'abs_da_dJ': dadJ})
    return out


def lean_ok():
    r = subprocess.run(['lake', 'env', 'lean', 'G1Grad.lean'], cwd=ROOT/'theory', stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=1800)
    return r.returncode == 0 and 'sorry' not in r.stdout + r.stderr, r.returncode, (r.stdout + r.stderr)[-2000:]


def decide(rows, jeps, lean):
    fails = []
    if any(r['two_post_vs_autodiff'] > TOL_EX for r in rows): fails.append('1_two_posterior')
    if any(r['fd_max_rel'] > TOL_FD for r in rows): fails.append('2_finite_difference')
    if any(r['gadget_post_err'] > TOL_EX for r in rows): fails.append('3_gadget_posterior')
    if any(r['gadget_grad_vs_autodiff'] > TOL_EX for r in rows): fails.append('4_gadget_gradient')
    if any(x['gadget_post_err'] > TOL_EX or x['fd_rel'] > TOL_FD for x in jeps): fails.append('5_J_eps')
    if any((not np.isfinite(z)) or abs(z) > Z_MAX for r in rows for z in r['iid_z']): fails.append('6_iid_oracle')
    if not lean: fails.append('lean')
    if not rows: fails.append('no_rows')
    return ('g1_pass' if not fails else 'g1_fail'), fails


def main():
    import mlflow
    from word_energy.tracking import RunContract, log_contract, tracking_uri
    t0 = time.monotonic(); ctx = funcs(); rows = []
    for name, p, wins in param_sets():
        for i, (w, cues) in enumerate(wins):
            r = check_window(ctx, p, int(w), list(cues), 35000 + 10*len(rows)); r['set'] = name; rows.append(r)
            print(json.dumps({k: (round(v, 3) if k == 'r_full' else v) for k, v in r.items() if k not in ('iid_z',)} | {'iid_z_max': round(max(abs(z) for z in r['iid_z']), 2)}), flush=True)
    jeps = j_eps_checks(ctx); print(json.dumps(jeps), flush=True)
    lok, lexit, ltail = lean_ok(); verdict, fails = decide(rows, jeps, lok)
    out = {'rows': rows, 'j_eps': jeps, 'lean': {'ok': lok, 'exit': lexit, 'tail': ltail}, 'verdict': verdict, 'fails': fails, 'seconds': time.monotonic() - t0,
           'max': {k: max(r[k] for r in rows) for k in ('two_post_vs_autodiff', 'fd_max_rel', 'gadget_post_err', 'gadget_grad_vs_autodiff')} | {'iid_abs_z': max(abs(z) for r in rows for z in r['iid_z'])}}
    (ROOT/'.g1_results.json').write_text(json.dumps(out, indent=1, default=str))
    mlflow.set_tracking_uri(tracking_uri()); mlflow.set_experiment('word-energy-sense-mechanism-gate')
    with mlflow.start_run(run_name='g1-fixture') as run:
        mlflow.set_tags({'stage': 'pindaan35-g1', 'execution_tier': 'classical', 'device_class': 'cpu_gpu_simulator', 'verdict': verdict, 'semcor_read': 'false'})
        log_contract(mlflow, RunContract('classical', 'cpu_gpu_simulator', 'G1: IB2 loss gradient vs two-posterior formula and gadget posteriors', 'loss = A_{S\\j} - A_S; f_S(h) = log rho + sum log p(c|w,h)', 'h in {+1,-1}; Ising6 cues',
                     'beta = 1', 'exact enumeration; IID oracle M=20000', 35, 'synthetic', 'toy R5 + 2 perturbations + R5c grid 0/38', 'gadget k<=2 (43 spins)', 'fixture only; no PT gradient, no training'), {'verdict': verdict})
        mlflow.log_dict(out, 'results.json'); mlflow.log_artifact(str(Path(__file__)), 'source_snapshot'); mlflow.log_artifact(str(ROOT/'theory'/'G1Grad.lean'), 'lean')
        print('RUN', run.info.run_id)
    print('VERDICT', verdict, fails, json.dumps(out['max']))


if __name__ == '__main__':
    main()
