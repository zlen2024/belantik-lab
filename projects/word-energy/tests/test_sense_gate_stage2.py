"""Unit checks for Stage 2 helpers (no MLflow, no training)."""
import unittest
import numpy as np

from scripts.build_sense_gate_windows import windows_for
from scripts.train_sense_gate_stage2 import ising_gates, make_posterior, vector_functions, vector_init
from word_energy.ising.exact_training import _imports
from word_energy.sense_gate_training import init_params, make_functions
from word_energy.star_posterior import StarPosterior, UntiedStarPosterior, unary_logits


class Stage2Test(unittest.TestCase):
    def test_window_rule_matches_semcor_collect_ordering(self):
        vocab = {w: i for i, w in enumerate(['the', 'bank', 'river', 'money', 'water', 'loan'])}
        docs = [{'rows': ['the river bank holds water and the money loan']}]
        center, cues, k, doc = windows_for(docs, vocab, stop={'the'})
        i = list(center).index(vocab['bank'])
        # nearest first, left before right at equal distance: river(-1), holds is OOV, water(+2), money(+5), loan(+6)
        self.assertEqual(cues[i][:k[i]].tolist(), [vocab['river'], vocab['water'], vocab['money'], vocab['loan']])
        self.assertTrue(np.all((k >= 2) & (k <= 4)))

    def test_vector_objectives_have_correct_gradients(self):
        jax, jnp, _ = _imports(); V = 12; fns = vector_functions(V, np.zeros(V)); p = vector_init(17, V)
        rng = np.random.default_rng(0); c = jnp.asarray(rng.integers(V, size=8)); u = jnp.asarray(rng.integers(V, size=(8, 4)))
        kk = jnp.full(8, 4); ng = jnp.asarray((np.asarray(c)[:, None] + rng.integers(1, V, size=(8, 5))) % V)
        for obj in ('O0', 'O1'):
            loss = fns[obj]; val, g = jax.value_and_grad(loss)(p, c, u, kk, ng)
            v = {q: jnp.asarray(rng.normal(size=np.shape(x))) for q, x in p.items()}; e = 1e-5
            fd = (float(loss({q: p[q]+e*v[q] for q in p}, c, u, kk, ng)) - float(loss({q: p[q]-e*v[q] for q in p}, c, u, kk, ng)))/(2*e)
            np.testing.assert_allclose(float(sum(jnp.vdot(g[q], v[q]) for q in p)), fd, rtol=1e-6)

    def test_gates_zero_coupling_is_exactly_flat(self):
        V = 40; rng = np.random.default_rng(1); fns = make_functions(6.0, V, np.zeros(V), True); p = init_params(17, V, 6.0, 5.5)
        center = np.repeat(np.arange(30, 33), 25)
        cues = np.stack([np.r_[rng.choice(np.arange(30, 40), 3, replace=False), -1] for _ in center])
        out = ising_gates(p, fns, {'gate_center': center, 'gate_cues': cues}, np.arange(30))
        self.assertEqual(out['n_targets'], 3); self.assertTrue(out['G3_pass']); self.assertAlmostEqual(out['lambda'], 5.5, places=10)

    def test_untied_arm_equals_tied_at_init_and_matches_exact_posterior(self):
        jax, jnp, _ = _imports(); V = 30; rng = np.random.default_rng(3)
        p = init_params(29, V, 6.0, 5.5); tied = make_functions(6.0, V, np.zeros(V), True); un = make_functions(6.0, V, np.zeros(V), True, True)
        q = dict(p, cue_biases=jnp.array(p['biases']), cue_internal=jnp.array(p['internal']))
        c = jnp.asarray(rng.integers(V, size=6)); u = jnp.asarray(rng.integers(V, size=(6, 4))); kk = jnp.full(6, 4); ng = jnp.zeros((6, 5), int)
        self.assertAlmostEqual(float(tied['O1'](p, c, u, kk, ng)), float(un['O1'](q, c, u, kk, ng)), places=12)
        q['cue_biases'] = q['cue_biases'] + jnp.asarray(rng.normal(size=q['cue_biases'].shape))
        g = np.asarray(un['coupling'](q)); ref = make_posterior(q, g, 'untied-test')
        self.assertIsInstance(ref, UntiedStarPosterior)
        ours = np.asarray(un['center_posterior'](q, c, u, kk))
        np.testing.assert_allclose(ours, ref.batch(np.asarray(c), np.asarray(u).tolist()), atol=1e-12)
        # tied/untied disagree once the cue code moves (the arm is not a no-op)
        self.assertGreater(np.abs(ours - np.asarray(tied['center_posterior'](q, c, u, kk))).max(), 1e-3)
        # same logits for both roles reproduce StarPosterior exactly
        L = unary_logits(np.asarray(p['biases']), np.asarray(p['internal']))
        np.testing.assert_allclose(UntiedStarPosterior(L, L, g, 'a').posterior(3, [4, 5]), StarPosterior(L, g, 'b').posterior(3, [4, 5]), atol=1e-14)

    def test_untied_vector_gradient(self):
        jax, jnp, _ = _imports(); V = 12; fns = vector_functions(V, np.zeros(V), True); p = vector_init(17, V); rng = np.random.default_rng(5)
        p['ctx_emb'] = jnp.asarray(rng.normal(size=p['emb'].shape))
        c = jnp.asarray(rng.integers(V, size=8)); u = jnp.asarray(rng.integers(V, size=(8, 4))); kk = jnp.full(8, 4); ng = jnp.zeros((8, 5), int)
        val, g = jax.value_and_grad(fns['O1'])(p, c, u, kk, ng)
        v = {q: jnp.asarray(rng.normal(size=np.shape(x))) for q, x in p.items()}; e = 1e-5
        fd = (float(fns['O1']({q: p[q]+e*v[q] for q in p}, c, u, kk, ng)) - float(fns['O1']({q: p[q]-e*v[q] for q in p}, c, u, kk, ng)))/(2*e)
        np.testing.assert_allclose(float(sum(jnp.vdot(g[q], v[q]) for q in p)), fd, rtol=1e-6)
        self.assertGreater(float(jnp.abs(g['ctx_emb']).sum()), 0)

    def test_pindaan8_arms_and_pseudoword_posterior_parity(self):
        from scripts.train_sense_gate_stage2 import ARMS2, PRIOR_BY_ARM
        from scripts.evaluate_pseudoword_models import posterior, aucs
        from scripts.validate_pseudoword_v3b import sample_typed
        from scripts.validate_pseudoword_auc import sample_pairs
        self.assertEqual(ARMS2['Duf'], ARMS2['Du']); self.assertEqual(ARMS2['V1uf'], ARMS2['V1u'])
        self.assertEqual(PRIOR_BY_ARM, {'Duf': 1.0, 'V1uf': 1.0})
        jax, jnp, _ = _imports(); V = 30; rng = np.random.default_rng(7)
        p = init_params(17, V, 6.0, 5.5); un = make_functions(6.0, V, np.zeros(V), True, True)
        q = dict(p, cue_biases=jnp.asarray(rng.normal(size=p['biases'].shape)), cue_internal=jnp.asarray(rng.normal(size=p['internal'].shape)),
                 interaction=jnp.asarray(rng.normal(size=6)))
        n = 40; c = rng.integers(V, size=n); k = rng.integers(2, 5, size=n)
        u = np.array([list(rng.choice(V, size=kk, replace=False)) + [-1]*(4-kk) for kk in k])
        ref = np.asarray(un['center_posterior'](q, jnp.asarray(c), jnp.asarray(u), jnp.asarray(k)))
        np.testing.assert_allclose(posterior({a: np.asarray(b) for a, b in q.items()}, c, u, k), ref, atol=1e-10)
        o = (rng.random(n) < .5).astype(int); doc = np.arange(n)
        pairs = (sample_pairs(o, doc, rng), sample_typed(o, doc, rng))
        z = aucs(posterior({a: np.asarray(b) for a, b in q.items()}, np.full(n, 3), u, k, zero_g=True), pairs)   # one target center
        self.assertTrue(all(abs(v - .5) < 1e-12 for v in z.values()))

if __name__ == '__main__':
    unittest.main()
