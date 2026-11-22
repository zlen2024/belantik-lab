"""Structure checks for planted-polysemy v2 (Pindaan 3) and the hand-built parameter sets."""
import unittest
import numpy as np

from scripts.check_sense_gate_v2_preference import VARIANTS, build, codebook
from word_energy.planted_polysemy import make_corpus, make_corpus_v2
from word_energy.star_posterior import local_mode_count, unary_logits
from scipy.special import softmax


class PlantedPolysemyV2Test(unittest.TestCase):
    def test_every_sense_cluster_is_shared_with_exactly_one_anchor(self):
        for n in (8, 6, 4):
            c = make_corpus_v2(n); tr = c['splits']['train']
            self.assertEqual(c['n_centers'], 3*n); self.assertEqual(len(c['anchor_clusters']), 2*n)
            for w in range(n):
                for s in range(2):
                    np.testing.assert_array_equal(c['clusters'][w][s], c['clusters'][n+2*w+s][0])
            self.assertEqual(len(tr['center']), 4*n*60)
            self.assertTrue(set(tr['k'].tolist()) <= {2, 3, 4})
            self.assertEqual(c['hashes'], make_corpus_v2(n)['hashes'])

    def test_v1_unchanged(self):
        self.assertEqual(make_corpus()['config']['version'], 'planted-polysemy-v1')

    def test_hand_built_variants_have_intended_modes(self):
        c = make_corpus_v2(6); self.assertEqual(len({tuple(x) for x in codebook(18)}), 18)
        for v in VARIANTS:
            q = softmax(unary_logits(*build(c, v)), axis=1)
            modes = local_mode_count(q[:6], 6)
            self.assertTrue(np.all(modes == (2 if v == 'Bi' else 1)), v)


if __name__ == '__main__':
    unittest.main()
