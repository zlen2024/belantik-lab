"""P46 decision table (fail-closed) and arm ordering."""
import sys, unittest
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import run_p46 as A


def H(bad=None, z=0., conv=True):
    return [{'arm': a, 'target': tg, 'k': k, 'z': (z if a == bad else 0.), 'converged': (conv if a == bad else True)} for a in A.ORDER for tg in (0, 1, 2, 3) for k in range(A.KEYS)]


def S(bad=None, z=0., conv=True):
    return [{'arm': a, 'j': j, 'z': (z if a == bad else 0.), 'converged': (conv if a == bad else True)} for a in A.ORDER for j in range(A.N_S)]


class Rules(unittest.TestCase):
    def test_decide(self):
        self.assertEqual(A.decide(True, H(), S())[0], 'p46_reduce_M3')
        self.assertEqual(A.decide(False, H(), S())[0], 'p46_invalid')
        self.assertEqual(A.decide(True, H()[:-1], S())[0], 'p46_invalid')
        self.assertEqual(A.decide(True, H(), S()[:-1] + [S()[0]])[0], 'p46_invalid')
        self.assertEqual(A.decide(True, H('R', conv=False), S())[0], 'p46_invalid')                 # reference arm must pass
        self.assertEqual(A.decide(True, H('M3', z=1.), S())[0], 'p46_reduce_M2')                    # zbar 1 > .67
        self.assertEqual(A.decide(True, H(), S('M2', z=.5))[0], 'p46_reduce_M1')                     # zbar_S .5 > .41
        self.assertEqual(A.decide(True, H(), S('M1', conv=False))[0], 'p46_keep_default')            # stop at first failure even if M2/M3 pass
        s = S(); s[-1] = dict(s[-1], z=3.8); self.assertEqual(A.decide(True, H(), s)[0], 'p46_reduce_M2')   # single |z| 3.8 > 3.74 on M3
        self.assertEqual(A.decide(True, H(), S('M3', z=float('nan')))[0], 'p46_invalid')

    def test_constants(self):
        from scipy.stats import norm
        self.assertAlmostEqual(A.Z_S, norm.isf(.005/54), places=2); self.assertEqual(A.N_S, 54)
        self.assertEqual([sum(A.ARMS[a]) for a in A.ORDER], [1200, 400, 250, 150])


if __name__ == '__main__':
    unittest.main()
