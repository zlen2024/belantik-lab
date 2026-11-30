"""P38 critic diagnostics (exploratory; never re-decides the frozen P38 verdict; local CPU only; no Modal).

Reads pw4_center/pw4_cues only, via run_p38.load_pw4 / make_pw2 (KeyGuard). FIT-dev is used only to describe
the cause of dL_ex > 0, not to select a new optimiser for a claim.

  .venv/Scripts/python scripts/p38_critic_diag.py > <scratch>/p38_critic_diag.txt
"""
from pathlib import Path
import io, hashlib, json, sys, time
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import run_p38 as Q
from word_energy import ising_selector_b as IBm
from word_energy.sense_gate_training import BATCH, CLIP, LR as TLR, batches

CENTER = ('a', 'kappa', 'pi'); CUE = ('biases', 'internal', 'b')


def load(name):
    blob = (ROOT/'.p38_train'/f'{name}.npz').read_bytes()
    with np.load(io.BytesIO(blob)) as z:
        return {k: np.asarray(z[k], np.float64) for k in z.files}, hashlib.sha256(blob).hexdigest()


def main():
    t0 = time.monotonic(); D, info = Q.load_pw4(); d, h2 = Q.make_pw2(D); assert info['keys_read'] == ['pw4_center', 'pw4_cues']
    cls = json.loads((ROOT/'.p38_classical.json').read_text()); assert h2 == cls['pw2_hashes']
    H = Q.Host(); jax, jnp, optax = H.jax, H.jnp, H.optax; ntr = len(d['train_center']); out = {}
    dc, du = d['dev_center'], d['dev_cues']; tc, tu = d['train_center'], d['train_cues']
    Ldev = lambda P: H.loss(P, dc, du)
    Lb = lambda P, idx: float(H._loss(P, jnp.asarray(tc[idx]), jnp.asarray(tu[idx])))

    def traj(s, opt, nb=Q.B, mask=None, record=False, P=None, st=None, steps=Q.T, batch_fn=None):
        P = H.P(load(f'IB2_{s}_start')[0]) if P is None else P; st = opt.init(P) if st is None else st; rec = []
        for t in range(steps):
            idx = batch_fn(t) if batch_fn else (Q.minibatch(ntr, s, t) if nb == Q.B else
                                                np.sort(np.random.default_rng(np.random.SeedSequence([38, s, t])).choice(ntr, nb, replace=False)))
            ws, us, _ = Q.posterior_rows(tc[idx], tu[idx][:, :2]); r = H.r_exact(P, ws, us); g = H.grad(P, ws, us, r, Q.coef(len(idx)))
            if mask is not None:
                g = {k: (v if k in mask else jnp.zeros_like(v)) for k, v in g.items()}
            u, st = opt.update(g, st, P); Pn = optax.apply_updates(P, u)
            if record:
                ga = H.autodiff(P, tc[idx], tu[idx]); gf, gaf = Q.flat(g), Q.flat(ga)
                uf = {k: np.asarray(v).ravel() for k, v in u.items()}
                rec.append({'t': t, 'Lb_before': Lb(P, idx), 'Lb_after': Lb(Pn, idx), 'Ldev_after': Ldev(Pn),
                            'grad_vs_autodiff_rel': float(np.abs(gf - gaf).max()/np.abs(gaf).max()),
                            'cos_g_autodiff': float(gf@gaf/np.linalg.norm(gf)/np.linalg.norm(gaf)),
                            'upd_norm': {k: float(np.linalg.norm(v)) for k, v in uf.items()},
                            'frac_ge_0.5lr': {k: float(np.mean(np.abs(v) >= .5*Q.LR)) for k, v in uf.items()},
                            'frac_nonzero_grad': {k: float(np.mean(np.asarray(g[k]) != 0)) for k in g},
                            'g_norm': {k: float(np.linalg.norm(np.asarray(g[k]))) for k in g}})
            P = Pn
        return P, rec

    for s in Q.SEEDS:
        th, sha = load(f'IB2_{s}_start'); assert sha == cls['manifest'][f'IB2_{s}_start']['sha256']; P0 = H.P(th); L0 = Ldev(P0); o = {'L0': L0}
        # A/B: exact twin reproduction with per-step record
        P, rec = traj(s, optax.adam(Q.LR), record=True); o['dL_ex_repro'] = Ldev(P) - L0; o['twin_steps'] = rec
        # first-order sign check on step-0 minibatch: L_b(P0 - eps g) < L_b(P0)
        idx = Q.minibatch(ntr, s, 0); ws, us, _ = Q.posterior_rows(tc[idx], tu[idx][:, :2]); g = H.grad(P0, ws, us, H.r_exact(P0, ws, us), Q.coef(Q.B))
        gn2 = float(Q.flat(g)@Q.flat(g)); o['first_order'] = []
        for eps in (1e-4, 1e-3, 1e-2):
            Pe = {k: P0[k] - eps*g[k] for k in P0}; o['first_order'].append({'eps': eps, 'dLb': Lb(Pe, idx) - Lb(P0, idx), 'pred': -eps*gn2})
        # C: controls (diagnostic only)
        C = {}
        C['adam1e-2_clip5'] = Ldev(traj(s, optax.chain(optax.clip_by_global_norm(CLIP), optax.adam(Q.LR)))[0]) - L0
        C['adam1e-3'] = Ldev(traj(s, optax.adam(1e-3))[0]) - L0
        C['adam1e-2_B128'] = Ldev(traj(s, optax.adam(Q.LR), nb=128)[0]) - L0
        C['sgd_lr1'] = Ldev(traj(s, optax.sgd(1.))[0]) - L0
        C['sgd_lr10'] = Ldev(traj(s, optax.sgd(10.))[0]) - L0
        C['adam1e-2_center_only'] = Ldev(traj(s, optax.adam(Q.LR), mask=CENTER)[0]) - L0
        C['adam1e-2_cue_only'] = Ldev(traj(s, optax.adam(Q.LR), mask=CUE)[0]) - L0
        # D: reconstruct the frozen training loop to 500 updates locally, then continue 16 updates with its Adam state
        f = IBm.make_functions(); p = IBm.init_params(s, 2000, 2000, 'IB2'); order = batches(ntr, s, 500 + Q.T)
        opt = optax.chain(optax.clip_by_global_norm(CLIP), optax.adam(TLR)); st = opt.init(p)

        @jax.jit
        def step(p, st, c, u):
            v, gr = jax.value_and_grad(f['loss'])(p, c, u); up, st = opt.update(gr, st, p); return optax.apply_updates(p, up), st
        for u in range(500):
            p, st = step(p, st, jnp.asarray(tc[order[u]]), jnp.asarray(tu[order[u]]))
        o['recon_max_abs_diff_vs_theta_s'] = float(max(np.abs(np.asarray(p[k]) - th[k]).max() for k in th))
        Lr = Ldev(p); o['recon_L500'] = Lr; pc, stc = p, st
        for u in range(500, 500 + Q.T):
            pc, stc = step(pc, stc, jnp.asarray(tc[order[u]]), jnp.asarray(tu[order[u]]))
        C['continue_frozen_loop_16x128'] = Ldev(pc) - Lr
        # warm Adam state (from the loop) but P38's B=16 minibatches and no clip: isolates "fresh state" from "B=16"
        Pw, _ = traj(s, optax.adam(TLR), P=p, st=st[1], batch_fn=lambda t: Q.minibatch(ntr, s, t))
        C['warm_adam_state_B16'] = Ldev(Pw) - Lr
        o['controls'] = C; out[s] = o
        print(s, json.dumps({k: v for k, v in o.items() if k != 'twin_steps'}), flush=True)
        for r in rec:
            print('  t', r['t'], 'Lb %.4f->%.4f' % (r['Lb_before'], r['Lb_after']), 'Ldev %.4f' % r['Ldev_after'], 'gradrel %.1e' % r['grad_vs_autodiff_rel'],
                  'upd', {k: round(v, 3) for k, v in r['upd_norm'].items()}, 'frac>=.5lr', {k: round(v, 3) for k, v in r['frac_ge_0.5lr'].items()}, flush=True)
    out['wall_s'] = time.monotonic() - t0
    Path(sys.argv[1] if len(sys.argv) > 1 else ROOT/'.p38_critic_diag.json').write_text(json.dumps(out, indent=1, default=str))


if __name__ == '__main__':
    main()
