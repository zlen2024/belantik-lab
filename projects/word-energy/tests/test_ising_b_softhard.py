"""Pindaan 19 fixtures: surrogate value vs an independent loop, hard one-hot with tie-break, stop-gradient, init/batches, decision table."""
import sys, time, unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import run_ising_b_softhard as SH, run_ising_b_purity as P, run_ising_b_frozen as F
from word_energy import ising_selector_b as IBm
from word_energy.ising.exact_training import _imports


def small():
    jax, jnp, _ = _imports(); p = IBm.init_params(5, 4, 12, 'IB2'); rng = np.random.default_rng(3)
    p['kappa'] = jnp.asarray(rng.normal(size=p['kappa'].shape)); p['pi'] = jnp.asarray(rng.normal(size=4))
    c = jnp.asarray([0, 1, 2, 3, 1]); u = jnp.asarray([[0, 3, 5, -1], [1, 2, -1, -1], [4, 4, 7, 9], [11, 0, 2, -1], [6, 8, 10, 3]])
    return p, c, u


def loop_loss(p, c, u, arm):
    """Independent numpy reference: per window, per held-out j, posterior from the other cues."""
    f = IBm.make_functions(); sc = np.asarray(f['scores'](p, c)); lp = sc - np.log(np.exp(sc - sc.max(-1, keepdims=True)).sum(-1, keepdims=True)) - sc.max(-1, keepdims=True)
    lr = np.asarray(f['log_prior'](p, c)); tot = []
    for b in range(len(c)):
        js = [j for j in range(u.shape[1]) if int(u[b, j]) >= 0]; vals = []
        for j in js:
            other = lr[b] + sum(lp[b, :, int(u[b, i])] for i in js if i != j); q = np.exp(other - other.max()); q /= q.sum()
            if arm == 'hard':
                q = np.eye(2)[int(np.argmax(q))]
            vals.append(-sum(q[z]*(lr[b, z] + lp[b, z, int(u[b, j])]) for z in range(2)))
        tot.append(np.mean(vals))
    return float(np.mean(tot))


class Surrogate(unittest.TestCase):
    def test_value_matches_loop(self):
        p, c, u = small()
        for arm in SH.ARMS:
            self.assertAlmostEqual(float(SH.make_functions(arm)['loss'](p, c, u)), loop_loss(p, c, u, arm), places=10)

    def test_hard_tie_break_is_first_component(self):
        _, jnp, _ = _imports(); p, c, u = small(); p['kappa'] = jnp.zeros_like(p['kappa']); p['pi'] = jnp.zeros_like(p['pi'])   # exact ties
        q, *_ = SH.make_functions('hard')['responsibilities'](p, c, u); q = np.asarray(q)
        self.assertTrue(np.all(q[:, 0, :] == 1.0) and np.all(q[:, 1, :] == 0.0))

    def test_no_gradient_through_q(self):
        """Gradient of the surrogate equals the gradient of -sum q_fixed[...] with q held as a constant."""
        jax, jnp, _ = _imports(); p, c, u = small(); f = SH.make_functions('soft'); g = IBm.make_functions()
        q, *_ = f['responsibilities'](p, c, u)

        def fixed(pp):
            l, mask = g['cue_logp'](pp, c, u); lr = g['log_prior'](pp, c); t = -(q*(lr[:, :, None] + l)).sum(1)*mask
            return jnp.mean(t.sum(-1)/mask.sum(-1))
        a, b = jax.grad(f['loss'])(p, c, u), jax.grad(fixed)(p)
        for k in a:
            np.testing.assert_allclose(np.asarray(a[k]), np.asarray(b[k]), rtol=1e-10, atol=1e-12)

    def test_original_ce_untouched_and_training_runs(self):
        D = P.generate17(P.GENS[0], 'mixed'); f = SH.make_functions('hard'); p0 = IBm.init_params(17, P.N_C, P.N_Q, 'IB2')
        self.assertIs(f['per_position_loss'].__name__, 'per_position_loss')
        p, h = F.optimise_masked(f, p0, D['train_center'], D['train_cues'], 17, time.monotonic(), F.grad_mask(p0, None), updates=20)
        self.assertTrue(np.isfinite(np.array(h)).all())


class Decision(unittest.TestCase):
    def cells(self, soft_p, hard_p, soft_m, hard_m, oracle=.99):
        return {(g, c): {'oracle': oracle, 'soft': {'pure': soft_p, 'mixed': soft_m}[c], 'hard': {'pure': hard_p, 'mixed': hard_m}[c]}
                for g in P.GENS for c in SH.CONDS}

    def test_table(self):
        R = SH.decide_rule
        self.assertEqual(R(self.cells(.98, .98, .58, .58, oracle=.89))[0], 'generator_invalid')
        self.assertEqual(R(self.cells(.60, .98, .58, .90))[0], 'soft_surrogate_breaks')
        self.assertEqual(R(self.cells(.98, .60, .58, .90))[0], 'hard_breaks_pure')
        self.assertEqual(R(self.cells(.98, .98, .58, .95))[0], 'hard_rescues_mixed')
        self.assertEqual(R(self.cells(.98, .98, .58, .65))[0], 'hard_helps_mixed')
        self.assertEqual(R(self.cells(.98, .98, .58, .59))[0], 'no_hard_effect')
        self.assertEqual(R(self.cells(.98, .98, .65, .58))[0], 'hard_hurts_mixed')
        self.assertEqual(R(self.cells(.98, .90, .58, .65))[0], 'hard_soft_ambiguous')


if __name__ == '__main__':
    unittest.main()
