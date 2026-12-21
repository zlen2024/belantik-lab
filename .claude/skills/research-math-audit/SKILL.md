---
name: research-math-audit
description: "Audit derivations, assumptions, signs, dimensions, exact fixtures and numerical agreement for Word Energy, Ising, Gaussian mixtures, spring compression, Schur complements and thermodynamic experiments. Use when checking an equation against code or deciding whether a mathematical claim needs formal proof."
---

# Research math audit

For source provenance and review notes, see [REFERENCES.md](REFERENCES.md).

1. Locate the active project README, protocol, exact equation and corresponding code. Record the claim, source locator, variable domains, units or dimensionless conventions, shapes, indexing, and assumptions. State what changes if an assumption fails.
2. Derive the smallest meaningful result by hand. Check sign, factors, limiting cases and invariances. Try a counterexample to the broadest claim before investing in a proof. Use independently computed reference values and tolerances from the protocol. A fixture that calls the implementation under test is circular.
3. Map the math to code identifiers and record the fixture inputs, expected result, measured result and command. Use existing lightweight checks first. Keep frozen splits, gates and evaluation budgets intact. If the claim requires a reusable formal theorem, hand off the exact statement to `research-lean-formalize`.
4. Report the derivation, exact or numerical evidence, remaining uncertainty, and what the result permits the experiment to conclude. Numerical agreement is scoped to its fixture. A simulator check establishes only the tested simulator behavior.

## Research-to-proof boundary

- Classify each claim as an exact mathematical identity, implementation equivalence, numerical approximation, statistical inference, or physical measurement. Specify which one is under review; do not use a theorem to certify a Python/JAX implementation, Monte Carlo mixing, semantic understanding or hardware performance without separate evidence.
- Make a traceable claim card: source and version/locator; equation and domains; assumptions and quantifiers; relevant implementation paths and sign/shape/edge conventions; target observable; exact or approximate status; proposed counterexample or independent fixture; proof and experimental status. If the evidence is insufficient, say which link is missing.
- For probability models, record state space, normalization, positivity and temperature conventions. Separate exact finite sums from sampler estimates and finite-precision computations. For continuous models state integrability, invertibility/positive definiteness and conditions needed to exchange limits, derivatives or integrals. These are obligations to check, not assumptions to add silently.
- When results are empirical, preserve the preregistered data splits, controls and statistical uncertainty. A formal proof of a loss identity cannot establish a generalization claim or a measurement on a physical chip.

## Word Energy

- Start in `projects/word-energy` and use the matching Ising/Z1 or Gaussian plan. For Ising, write the energy sign, whether beta is absorbed, spin encoding, edge counting, and whether normalizers are per token or per window. Enumerate the 64 states of the existing six-spin fixture for a joint comparison when applicable. Check conditional log odds by subtracting the two energies and confirm positive mass sums to one.
- For F3, test the zero-coupling limit from the plan. A joint-only constant K cancels from normalized probabilities within that window but adds K to F3; it can affect scores across windows. In contrast, consistent per-occurrence unary energy shifts applied both to the joint and each corresponding unary partition cancel from F3.
- Inspect the actual version of `word_energy/ising/model.py`: `physical_energy` incorporates beta despite its name, and `normalised_free_energy` returns `-log Z_joint + sum log Z_unary`. Check `normalize_spokes`, window size, repeated token occurrences and singleton/empty-window behavior against the relevant protocol and historical run; corrected and legacy settings differ. Do not transfer this convention to other model files without checking them.
- For Gaussian mixtures, check normalized component densities, weights summing to one, strictly positive variances, overlap symmetry and a single-component known answer. Compare joint quadrature to the documented numerical reference with the same region boundaries. Separate integration error from sampler error and precision or tail underflow.
- Use the existing local MLflow run contract if the audit accompanies a tracked experiment. Keep exact identities, quadrature, Monte Carlo estimates and semantic claims distinct.

## Spring Compression

- Start with `projects/spring-compression/PROTOCOL.md`. State the convention `E=1/2 [x;y]^T H [x;y] - [b_x;b_y]^T [x;y] + c`, shapes and symmetric block partition A, B, C. With C positive definite, complete the square and check S = A - B C^-1 B^T and b_eff = b_x - B C^-1 b_y. Check S positive definite and positive temperature for a normalizable full Gaussian. Use linear solves in numerical verification.
- With that convention, retain the minimum's constant `c_eff = c - (1/2) b_y^T C^-1 b_y`. Minimizing over auxiliary variables and integrating them out are distinct operations: the Gaussian integral contributes a determinant/temperature factor, so check it for partition functions and free energy even if it cancels from a normalized visible density.
- For the existing grounded K4/star case, check S = 5I - 11^T exactly, with 1 the four-vector of ones. Its uniform mode has eigenvalue 1 and its three contrast modes have eigenvalue 5. Compare visible mean and covariance at the same temperature. Treat equality of dynamics, ACF, ESS and time-to-accuracy as separate questions.
- For mobility questions consult `MOBILITY_PROTOCOL.md`: distinguish drift and noise, stationary distributions, convergence and observable-specific ESS. Name mobility and force parameters unambiguously. A stationary or detailed-balance result alone is not a mixing or finite-time accuracy proof.
