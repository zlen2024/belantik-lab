# Plan A repair — fixed Q/K product readout (freeze before ranking)

Astra 6.3 HIGH reviewed failed Plan A seed17. MLflow confirmed three completed arms. A1−A0 = −.066786, paired central 95% CI [−.144250,−.013540]. A2−A0 = −.010516 [−.077341,+.050000]. A1 has lower online training loss, which does not establish synonym quality. No obvious sign, shape, scatter or manifest bug. Width comparison remains inconclusive. Plan A full-budget gate failed. This is the one allowed bounded repair from the approved roadmap.

## Hypothesis and control

The untied model learns two role-specific intrinsic landscapes but existing readout only uses Q. Freeze A1 seed17 final checkpoint, equal weight for both role affinities, no tuning, no SGD. The alternative score for anchor a and candidate w is exactly

$$
R(a,w)=\frac12[\log BC(Q_a,Q_w)+\log BC(K_a,K_w)].
$$

This equals the log geometric mean of two BC coefficients and ranks identically to log BC of their independent product distribution. It tests whether discarded role information is useful. When Q=K it equals the original tied score exactly. It increases readout work and uses both stored parameter banks, which may be evaluated as two separate 298-spin pair programs or a combined logical layout of 596 spins. Any physical mapping of the combined graph requires separate verification.

- Evaluate once on the same development 60 anchors and full 150k candidate vocabulary, excluding self and ties by ID. Compare to held-fixed A0, Q-only A1, and Word2Vec d300. Use 20,000 paired cluster draws seed1807, central 95% interval (.025/.975).
- No K-only, adaptive weights, or extra readout sweep. Check local Q-only top10 parity against recorded remote rankings as an implementation check, but do not select based on new labels.
- Gate follows A3: if repair MRR or Hit count beats A0 on seed17, preserve it and consider confirmatory seeds under separately bounded compute. If neither beats A0, stop Plan A's current branch. Stretch .50 / 55 hits remains unmet unless directly measured.

[Lean] Astra checked `role_affinity` on pinned Lean 4.36.0 / Mathlib fc4f59e with `lake env lean --stdin`, exit 0. For finite sets s,t in a commutative semiring, ∑i∈s ∑j∈t (qaᵢ kaⱼ)(qwᵢ kwⱼ) = (∑i∈s qaᵢ qwᵢ)(∑j∈t kaⱼ kwⱼ). Take the arrays as square-root probabilities to obtain the stated product-affinity identity. Targeted import `Mathlib.Algebra.BigOperators.Ring.Finset`, `#print axioms` reports propext, Classical.choice, Quot.sound. The proof covers the mathematical identity; empirical improvement and code parity are measured separately.
