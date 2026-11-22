"""Pindaan 9 R2: enumerable fixture checks for model B (no MLflow, no training)."""
import itertools
import unittest

import numpy as np

from word_energy.ising.exact_training import _imports
from word_energy.sense_mixture_b import init_params, make_functions


def brute(p, center, cues):
    """Loop reference: per-window loss and full posterior from explicit probabilities."""
    e, b, t, pi = (np.asarray(p[k]) for k in ('e', 'b', 't', 'pi'))
    losses, posts = [], []
    for w, row in zip(center, cues):
        cs = [c for c in row if c >= 0]; K = t.shape[1]
        rho = np.exp(pi[w]) / np.exp(pi[w]).sum()
        pc = np.array([np.exp(e @ t[w, z] + b) / np.exp(e @ t[w, z] + b).sum() for z in range(K)])   # (K, V)
        terms = []
        for j, y in enumerate(cs):
            X = cs[:j] + cs[j+1:]
            r = rho * np.prod([pc[:, c] for c in X], axis=0); r /= r.sum()
            terms.append(-np.log((r * pc[:, y]).sum()))
        losses.append(np.mean(terms))
        r = rho * np.prod([pc[:, c] for c in cs], axis=0); posts.append(r / r.sum())
    return np.mean(losses), np.array(posts)


class SenseMixtureBTest(unittest.TestCase):
    def setUp(self):
        self.jax, self.jnp, _ = _imports(); self.f = make_functions(); rng = np.random.default_rng(11)
        self.V, self.W = 9, 4
        self.center = rng.integers(self.W, size=7); k = rng.integers(2, 5, size=7)
        self.cues = np.array([list(rng.integers(self.V, size=kk)) + [-1]*(4 - kk) for kk in k])

    def rand_params(self, K, d=3, seed=0):
        p = init_params(seed, self.W, self.V, K, d); rng = np.random.default_rng(seed + 100)
        return {k: self.jnp.asarray(np.asarray(v) + rng.normal(size=np.shape(v))) for k, v in p.items()}

    def J(self, x):
        return self.jnp.asarray(x)

    def test_e_brute_force_loss_and_posterior(self):
        for K in (1, 2, 3):
            p = self.rand_params(K, seed=K)
            ref_loss, ref_post = brute(p, self.center, self.cues)
            self.assertAlmostEqual(float(self.f['loss'](p, self.J(self.center), self.J(self.cues))), ref_loss, places=12)
            np.testing.assert_allclose(np.asarray(self.f['posterior'](p, self.J(self.center), self.J(self.cues))), ref_post, atol=1e-12)
            # normalisation of p(c|w,z)
            logits = np.einsum('wzd,vd->wzv', np.asarray(p['t']), np.asarray(p['e'])) + np.asarray(p['b'])
            pc = np.exp(logits - logits.max(-1, keepdims=True)); pc /= pc.sum(-1, keepdims=True)
            np.testing.assert_allclose(pc.sum(-1), 1, atol=1e-14)

    def test_a_identical_components_reduce_to_k1(self):
        p1 = self.rand_params(1, seed=4)
        p2 = dict(p1, t=self.jnp.concatenate([p1['t'], p1['t']], 1), pi=self.jnp.asarray(np.random.default_rng(5).normal(size=(self.W, 2))))
        c, u = self.J(self.center), self.J(self.cues)
        self.assertAlmostEqual(float(self.f['loss'](p2, c, u)), float(self.f['loss'](p1, c, u)), places=12)
        rho = np.exp(np.asarray(p2['pi'])); rho /= rho.sum(1, keepdims=True)
        np.testing.assert_allclose(np.asarray(self.f['posterior'](p2, c, u)), rho[self.center], atol=1e-12)
        # B-L4c numerically: identical components receive identical gradients
        g = self.jax.grad(self.f['loss'])(dict(p2, pi=self.jnp.zeros((self.W, 2))), c, u)
        np.testing.assert_allclose(np.asarray(g['t'])[:, 0], np.asarray(g['t'])[:, 1], atol=1e-14)

    def test_b_opposing_cues_select_component(self):
        e = np.zeros((3, 2)); e[0, 0] = e[1, 1] = 10.0
        p = {'e': self.J(e), 'b': self.J(np.zeros(3)), 't': self.J(np.array([[[1.0, 0], [0, 1.0]]])), 'pi': self.J(np.zeros((1, 2)))}
        post = np.asarray(self.f['posterior'](p, self.J(np.zeros(2, int)), self.J(np.array([[0, 0, -1, -1], [1, 1, -1, -1]]))))
        self.assertGreaterEqual(post[0, 0], .99); self.assertGreaterEqual(post[1, 1], .99)

    def test_c_component_relabelling(self):
        p = self.rand_params(2, seed=7); c, u = self.J(self.center), self.J(self.cues)
        q = dict(p, t=p['t'][:, ::-1], pi=p['pi'][:, ::-1])
        self.assertAlmostEqual(float(self.f['loss'](q, c, u)), float(self.f['loss'](p, c, u)), places=12)
        np.testing.assert_allclose(np.asarray(self.f['posterior'](q, c, u)), np.asarray(self.f['posterior'](p, c, u))[:, ::-1], atol=1e-12)

    def test_d_gradient_finite_difference(self):
        for K in (1, 2):
            p = self.rand_params(K, seed=20 + K); c, u = self.J(self.center), self.J(self.cues); rng = np.random.default_rng(3)
            g = self.jax.grad(self.f['loss'])(p, c, u); v = {k: self.J(rng.normal(size=np.shape(x))) for k, x in p.items()}; eps = 1e-6
            fd = (float(self.f['loss']({k: p[k] + eps*v[k] for k in p}, c, u)) - float(self.f['loss']({k: p[k] - eps*v[k] for k in p}, c, u)))/(2*eps)
            np.testing.assert_allclose(float(sum(self.jnp.vdot(g[k], v[k]) for k in p)), fd, rtol=1e-6)

    def test_f_tv_multiset_invariant_under_occurrence_permutation(self):
        p = self.rand_params(2, seed=9); P = np.asarray(self.f['posterior'](p, self.J(self.center), self.J(self.cues)))
        tv = lambda Q: sorted(.5*np.abs(Q[i] - Q[j]).sum() for i, j in itertools.combinations(range(len(Q)), 2))
        perm = np.random.default_rng(1).permutation(len(P))
        np.testing.assert_allclose(tv(P[perm]), tv(P), atol=1e-15)

    def test_init_rule(self):
        p = init_params(17, 5, 7, 2, 21)
        self.assertEqual(p['t'].shape, (5, 2, 21)); self.assertTrue(np.all(np.asarray(p['pi']) == 0))
        diff = np.asarray(p['t'])[:, 1] - np.asarray(p['t'])[:, 0]
        self.assertLess(np.abs(diff).max(), .1); self.assertGreater(np.abs(diff).max(), 0)


if __name__ == '__main__':
    unittest.main()
