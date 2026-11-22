"""Pindaan 10 R2: enumerable fixture checks for the Ising selector model IB (no MLflow, no training)."""
import itertools
import unittest

import numpy as np

from word_energy.ising.exact_training import _imports
from word_energy.ising_selector_b import init_params, make_functions
from word_energy.star_posterior import states, unary_logits

S = states(6)


def np_params(p):
    return {k: np.asarray(v) for k, v in p.items()}


def ref_scores(p, w):
    """score[z, c] by direct logsumexp over the 64 leaf states."""
    L = unary_logits(p['biases'], p['internal']); lq = L - np.log(np.exp(L).sum(1, keepdims=True))
    ts = [p['a'][w] + p['kappa'][w], p['a'][w] - p['kappa'][w]] if 'kappa' in p else [p['a'][w]]
    out = []
    for t in ts:
        x = lq + (S@t)[None, :]; m = x.max(1, keepdims=True); out.append((np.log(np.exp(x - m).sum(1, keepdims=True)) + m)[:, 0] + p['b'])
    return np.array(out), lq


def ref_prior(p, w):
    if 'pi' not in p:
        return np.array([1.0])
    s = 1/(1 + np.exp(-p['pi'][w])); return np.array([s, 1 - s])


class IsingSelectorBTest(unittest.TestCase):
    def setUp(self):
        self.jax, self.jnp, _ = _imports(); self.f = make_functions(); rng = np.random.default_rng(13); self.V, self.W = 7, 3
        self.center = rng.integers(self.W, size=6); k = rng.integers(2, 5, size=6)
        self.cues = np.array([list(rng.integers(self.V, size=kk)) + [-1]*(4 - kk) for kk in k])

    def params(self, arm='IB2', seed=0):
        p = init_params(seed, self.W, self.V, arm); rng = np.random.default_rng(seed + 50)
        return {k: self.jnp.asarray(np.asarray(v) + .7*rng.normal(size=np.shape(v))) for k, v in p.items()}

    def J(self, x):
        return self.jnp.asarray(x)

    def test_e_scores_loss_posterior_brute_force(self):
        for arm in ('IB2', 'IB1'):
            p = self.params(arm, 1); q = np_params(p)
            sc = np.asarray(self.f['scores'](p, self.J(np.arange(self.W))))
            for w in range(self.W):
                np.testing.assert_allclose(sc[w], ref_scores(q, w)[0], atol=1e-11)
            losses, posts = [], []
            for w, row in zip(self.center, self.cues):
                s, _ = ref_scores(q, w); lp = s - np.log(np.exp(s).sum(1, keepdims=True)); rho = ref_prior(q, w); cs = [c for c in row if c >= 0]
                np.testing.assert_allclose(np.exp(lp).sum(1), 1, atol=1e-13)
                t = []
                for j, y in enumerate(cs):
                    X = cs[:j] + cs[j+1:]; r = rho*np.exp(sum(lp[:, c] for c in X)); r /= r.sum(); t.append(-np.log((r*np.exp(lp[:, y])).sum()))
                losses.append(np.mean(t)); r = rho*np.exp(sum(lp[:, c] for c in cs)); posts.append(r/r.sum())
            self.assertAlmostEqual(float(self.f['loss'](p, self.J(self.center), self.J(self.cues))), np.mean(losses), places=11)
            np.testing.assert_allclose(np.asarray(self.f['posterior'](p, self.J(self.center), self.J(self.cues))), np.array(posts), atol=1e-11)

    def test_a_joint_star_enumeration_marginal_equals_posterior(self):
        """IB-L2 numerically: enumerate (h, u1, u2) of the Ising star with clamped cues c1, c2."""
        p = self.params('IB2', 2); q = np_params(p); w, c1, c2 = 1, 2, 5
        s, lq = ref_scores(q, w); logZ = np.log(np.exp(s).sum(1)); rho = ref_prior(q, w); ts = [q['a'][w] + q['kappa'][w], q['a'][w] - q['kappa'][w]]
        joint = np.zeros(2)
        for z in range(2):
            for i, j in itertools.product(range(64), repeat=2):
                E = -(ts[z]@S[i]) - lq[c1, i] - (ts[z]@S[j]) - lq[c2, j]          # energy of the two leaf blocks
                joint[z] += rho[z]*np.exp(-E + q['b'][c1] + q['b'][c2] - 2*logZ[z])
        joint /= joint.sum()
        post = np.asarray(self.f['posterior'](p, self.J([w]), self.J([[c1, c2, -1, -1]])))[0]
        np.testing.assert_allclose(joint, post, atol=1e-12)

    def test_b_spin_flip(self):
        p = self.params('IB2', 3); c, u = self.J(self.center), self.J(self.cues)
        q = dict(p, kappa=-p['kappa'], pi=-p['pi'])
        self.assertAlmostEqual(float(self.f['loss'](q, c, u)), float(self.f['loss'](p, c, u)), places=12)
        np.testing.assert_allclose(np.asarray(self.f['posterior'](q, c, u)), np.asarray(self.f['posterior'](p, c, u))[:, ::-1], atol=1e-12)

    def test_c_zero_kappa_gives_prior(self):
        p = self.params('IB2', 4); p = dict(p, kappa=self.jnp.zeros_like(p['kappa']))
        post = np.asarray(self.f['posterior'](p, self.J(self.center), self.J(self.cues)))
        rho = np.array([ref_prior(np_params(p), w) for w in self.center]); np.testing.assert_allclose(post, rho, atol=1e-12)

    def test_d_gradient_finite_difference(self):
        for arm in ('IB2', 'IB1'):
            p = self.params(arm, 5); c, u = self.J(self.center), self.J(self.cues); rng = np.random.default_rng(6)
            g = self.jax.grad(self.f['loss'])(p, c, u); v = {k: self.J(rng.normal(size=np.shape(x))) for k, x in p.items()}; e = 1e-6
            fd = (float(self.f['loss']({k: p[k] + e*v[k] for k in p}, c, u)) - float(self.f['loss']({k: p[k] - e*v[k] for k in p}, c, u)))/(2*e)
            np.testing.assert_allclose(float(sum(self.jnp.vdot(g[k], v[k]) for k in p)), fd, rtol=1e-6)

    def test_f_energy_sign(self):
        t = np.array([.9, -.4, .3, -1.2, .05, .7]); E = -(S@t)        # uniform code: E = -t.u
        self.assertTrue(np.array_equal(S[np.argmin(E)], np.sign(t)))

    def test_ib1_posterior_constant(self):
        p = self.params('IB1', 7); post = np.asarray(self.f['posterior'](p, self.J(self.center), self.J(self.cues)))
        np.testing.assert_allclose(post, 1.0, atol=0)


if __name__ == '__main__':
    unittest.main()
