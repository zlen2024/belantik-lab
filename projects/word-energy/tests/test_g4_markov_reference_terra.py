import itertools
import unittest
import numpy as np
from scipy.stats import binom
from scripts.g4_markov_reference_terra import count_pmf, equal_tail_p


class MarkovReferenceTests(unittest.TestCase):
    def test_independent_limit_and_reflection(self):
        k = np.arange(121)
        got = count_pmf(.3, 0., chains=3, draws=40)
        np.testing.assert_allclose(got, binom.pmf(k, 120, .3), atol=5e-15, rtol=1e-12)
        np.testing.assert_allclose(got, count_pmf(.7, 0., chains=3, draws=40)[::-1], atol=5e-15, rtol=1e-12)

    def test_small_chain_against_enumeration(self):
        r, rho, n = .2, .6, 5
        p01 = r*(1-rho); p11 = r+rho*(1-r)
        exact = np.zeros(n+1)
        for seq in itertools.product((0, 1), repeat=n):
            p = r if seq[0] else 1-r
            for prev, cur in zip(seq, seq[1:]):
                p1 = p11 if prev else p01
                p *= p1 if cur else 1-p1
            exact[sum(seq)] += p
        np.testing.assert_allclose(count_pmf(r, rho, 1, n), exact, atol=1e-15)

    def test_known_counterexample_and_tail(self):
        pmf = count_pmf(.025, .55)
        self.assertAlmostEqual(equal_tail_p(172, pmf), 3.2466536716e-6, delta=2e-13)
        self.assertAlmostEqual(pmf[0], ((1-.025)*(1-.025*(1-.55))**99)**32, delta=2e-15)

    def test_invalid_inputs_fail(self):
        for r, rho in ((0., .5), (.5, 1.), (float('nan'), 0.), (.1, -.1)):
            with self.assertRaises(ValueError): count_pmf(r, rho)
        with self.assertRaises(ValueError): count_pmf(np.complex128(.5+.1j), .1, 1, 2)
        with self.assertRaises(ValueError): count_pmf(.5, np.complex128(.1+.1j), 1, 2)
        with self.assertRaises(ValueError): count_pmf(.5, .1, np.int64(2**62), np.int64(8))
        with self.assertRaises(ValueError): equal_tail_p(3, [.5, .5])
        with self.assertRaises(ValueError): equal_tail_p(0, [.1, .1])
        with self.assertRaises(ValueError): equal_tail_p(0, np.array([.5+100j,.5+200j]))


if __name__ == '__main__':
    unittest.main()
