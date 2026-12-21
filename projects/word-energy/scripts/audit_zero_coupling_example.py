"""Independent small-state check for the Lean research skill example (no training)."""
from itertools import product
from math import exp, log, fsum

import numpy as np

from word_energy.ising.model import IsingWordEnergy


def independent_f3(bias, internal, tokens, beta, coupling):
    states = tuple(product((-1.0, 1.0), repeat=2))

    def unary(i, s):
        return -beta * (bias[i][0] * s[0] + bias[i][1] * s[1] + internal[i] * s[0] * s[1])

    unary_z = [fsum(exp(-unary(i, s)) for s in states) for i in tokens]
    joint_z = fsum(
        exp(-fsum(unary(i, s) for i, s in zip(tokens, window))
            + beta * coupling / 2 * sum(window[0][d] * window[j][d]
                                         for j in (1, 2) for d in (0, 1)))
        for window in product(states, repeat=3)
    )
    return -log(joint_z) + fsum(log(z) for z in unary_z), joint_z, unary_z


def main():
    bias = np.array([[0.3, -0.5], [0.1, 0.7], [-0.2, 0.4]])
    internal = np.array([0.2, -0.1, 0.35])
    for tokens in ([0, 1, 2], [0, 1, 0]):
        for coupling in (0.0, 0.8):
            model = IsingWordEnergy(bias, internal, np.ones(2), beta=1.3,
                                    coupling_scale=coupling, normalize_spokes=True)
            reference, joint_z, unary_z = independent_f3(bias, internal, tokens, 1.3, coupling)
            actual = model.normalised_free_energy(np.array(tokens))
            assert abs(actual - reference) < 1e-12
            if coupling == 0.0:
                assert abs(joint_z - np.prod(unary_z)) < 1e-10
                assert abs(actual) < 1e-12
            print(f'tokens={tokens} coupling={coupling:.1f} '
                  f'Z_joint={joint_z:.12f} F3_ref={reference:.12f} '
                  f'F3_model={actual:.12f} abs_error={abs(actual-reference):.3g}')


if __name__ == '__main__':
    main()
