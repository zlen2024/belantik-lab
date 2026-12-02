"""Fail-closed check for logical-energy PT swaps of full gadget states.

Only equal residual coefficients across rungs make the residual contributions
cancel for every pair of swapped states. This checks coefficients, not the
implementation of the Metropolis swap or floating-point roundoff.
"""
from fractions import Fraction
import numpy as np


def _coefficients(biases, edges, couplings, n):
    b = np.asarray(biases, dtype=np.float64)
    j = np.asarray(couplings, dtype=np.float64)
    if b.shape != (n,) or j.ndim != 1 or len(edges) != len(j):
        raise ValueError('invalid energy shapes')
    if not np.isfinite(b).all() or not np.isfinite(j).all():
        raise ValueError('nonfinite energy coefficients')
    result = {('b', i): Fraction.from_float(float(v)) for i, v in enumerate(b)}
    for edge, v in zip(edges, j):
        x, y = map(int, edge)
        if x == y or not (0 <= x < n and 0 <= y < n):
            raise ValueError('invalid edge')
        key = ('j', min(x, y), max(x, y))
        result[key] = result.get(key, Fraction(0)) + Fraction.from_float(float(v))
    return result


def assert_swap_residual_shared(ladder, k):
    """Require gadget minus embedded logical energy to be rung-independent.

    Exact coefficient equality intentionally fails closed: approximate equality
    needs a separately specified error bound and must not silently pass here.
    """
    if not ladder or k < 1:
        raise ValueError('empty ladder or invalid k')
    nl = 1 + 6 * k
    ng = len(ladder[0]['gadget'][0])
    if ng < nl:
        raise ValueError('gadget has too few spins')
    residuals = []
    for rung in ladder:
        logical = _coefficients(*rung['logical'], nl)
        gadget = _coefficients(*rung['gadget'], ng)
        keys = set(logical) | set(gadget)
        residuals.append({key: gadget.get(key, Fraction(0)) - logical.get(key, Fraction(0))
                          for key in keys})
    reference = residuals[0]
    for residual in residuals[1:]:
        for key in set(reference) | set(residual):
            if reference.get(key, Fraction(0)) != residual.get(key, Fraction(0)):
                raise ValueError(f'swap residual differs across rungs at {key}')
    return True


def assert_cf_flip_residual_invariant(ladder, k):
    """Fail closed unless the residual (gadget minus embedded logical energy) is invariant under every cluster flip.

    The CF move flips the 6 leaves of a cue together with its internal auxiliaries and accepts with the LOGICAL weight difference;
    this equals the full gadget difference only if the residual is unchanged by the flip. For residual = sum c_i s_i + sum c_xy s_x s_y
    this holds for all states iff every single-spin coefficient on a flipped spin is 0 and every pair coefficient with exactly one flipped
    endpoint is 0 (pairs with both or neither endpoint flipped are unchanged). Exact rational arithmetic, as in the swap guard.
    """
    from scripts import run_p43 as p43
    if not ladder or k < 1:
        raise ValueError('empty ladder or invalid k')
    nl = 1 + 6 * k
    ng = len(ladder[0]['gadget'][0])
    sets = p43.cf_sets(ladder, k)
    for r, rung in enumerate(ladder):
        logical = _coefficients(*rung['logical'], nl)
        gadget = _coefficients(*rung['gadget'], ng)
        residual = {key: gadget.get(key, Fraction(0)) - logical.get(key, Fraction(0)) for key in set(logical) | set(gadget)}
        for leaves, aux in sets:
            flipped = set(leaves) | set(aux)
            for key, c in residual.items():
                if c == 0:
                    continue
                if key[0] == 'b' and key[1] in flipped:
                    raise ValueError(f'CF residual not invariant: bias on flipped spin {key[1]} (rung {r})')
                if key[0] == 'j' and ((key[1] in flipped) != (key[2] in flipped)):
                    raise ValueError(f'CF residual not invariant: coupling {key[1:]} crosses the flipped set (rung {r})')
    return True
