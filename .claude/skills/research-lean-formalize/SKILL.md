---
name: research-lean-formalize
description: "Translate a research equation, derivation, paper lemma or experiment invariant into a precise Lean 4 theorem and audit the statement against its mathematical source. Use for draft theorem design, Mathlib discovery, and checking assumptions before proof writing."
---

# Formalize research mathematics in Lean

Source provenance and review: [REFERENCES.md](../research-math-audit/REFERENCES.md).

1. Take a single claim from the current plan, derivation or source. Record the exact source locator. Identify the intended real, rational, finite, or measure-theoretic objects and the dependencies of each variable and constant. Prefer a small reusable lemma at the boundary between the derivation and the experiment.
2. Write an assumption-to-binder map, and state the theorem in plain mathematics. Search the existing project and pinned Mathlib for the needed definitions and equivalent lemmas. Explain any specialization explicitly, such as moving from arbitrary dimension to the K4 fixture.
3. Draft the full Lean declaration. Audit domains, coercions, indices, quantifiers, force terms, units or scaling, positivity, invertibility, and endpoint conditions against the source. Try instantiating the statement on a known-answer case. Check whether assumptions are satisfiable and whether the desired result has been smuggled into them. Record ambiguities and material semantic changes before freezing the statement.
4. For a requested proof, pass the audited statement and matching source to `research-lean-verify`. If there is a real statement ambiguity, return the candidate interpretations with the relevant source excerpt and its experimental consequence. Keep unverified drafts out of accepted proof modules and record their status as draft.

## Statement fidelity

- Distinguish the source's conclusion from assumptions: map every quantifier, domain, index, inequality direction and side condition to its Lean binder. Compare the elaborated declaration, including implicit parameters, project definitions, instances and imports, with the source; notation alone can conceal a different statement. Record relevant definition versions and, when practical, check that the theorem applies to an independently reconstructed intended type.
- Test the specification, not just its proof: construct a nontrivial satisfying example and, where useful, boundary cases and counterexamples to stronger variants. Check for empty domains, contradictory hypotheses, unused parameters and a conclusion assumed directly or indirectly. A failing test suggests an issue; passing examples do not establish equivalence to the source.
- When the source is ambiguous, separate reasonable candidate statements and the practical consequences. Specialization, changed assumptions or weakened conclusions must be explicitly labeled; do not quietly replace a frozen theorem with an easier one. Keep original research hypotheses distinct from additional hypotheses needed for a lemma.
- For a math-to-code claim, give the mapping from definitions and indices to code and state what remains unproved, including floating-point rounding and simulator/sampling behavior. Attach the audit or its link to the experiment record when the claim informs an experiment.

For Word Energy, start with finite-sum factorization at zero cross-token coupling or normalization under a constant energy shift. Keep log/exp and beta assumptions explicit. For Spring Compression, start with the four-visible, one-auxiliary quadratic identity, including the linear terms if the claim covers forces. Track marginal precision, covariance and stationarity as separate declarations. Use `research-math-audit` for the numerical test and implementation mapping.

Minimum handoff includes the source locator, mathematical statement, exact declaration, hypothesis map, reusable lemmas, and verification status. Drafting is possible without Lean. Label elaboration and proof status according to checks actually run.
