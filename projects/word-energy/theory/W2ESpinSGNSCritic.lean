import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

/-! Critic checks for notes/W2E_SPIN_SGNS_RESULT.md.

Source: `score` in experiments/w2e/sgns_spin_v1/spin_sgns.py,
`score = sum_i log (1 + tanh J * tanh h_i * tanh g_i)`.
In the theorems `τ` stands for `tanh J` with J > 0 (so 0 < τ < 1), and `u i`, `v i` for
`tanh h_i`, `tanh g_i` (so |u i| < 1, |v i| < 1); only those ranges are used.

These are statements about real numbers. They say nothing about training, sampling or hardware. -/

/-- Each dimension contributes between `log (1 - τ)` and `log (1 + τ)`. -/
theorem spin_dim_score_bounds (τ u v : ℝ) (h0 : 0 < τ) (h1 : τ < 1)
    (hu : |u| < 1) (hv : |v| < 1) :
    Real.log (1 - τ) < Real.log (1 + τ * u * v) ∧
      Real.log (1 + τ * u * v) < Real.log (1 + τ) := by
  have huv : |u * v| < 1 := by
    rw [abs_mul]
    exact mul_lt_one_of_nonneg_of_lt_one_left (abs_nonneg u) hu hv.le
  obtain ⟨hl, hr⟩ := abs_lt.mp huv
  have a : -τ < τ * (u * v) := by nlinarith
  have b : τ * (u * v) < τ := by nlinarith
  rw [mul_assoc]
  exact ⟨Real.log_lt_log (by linarith) (by linarith),
    Real.log_lt_log (by linarith) (by linarith)⟩

/-- The score of a `D`-dimensional pair is at least `D * log (1 - τ)`. -/
theorem spin_score_lower (D : ℕ) (τ : ℝ) (u v : Fin D → ℝ) (h0 : 0 < τ) (h1 : τ < 1)
    (hu : ∀ i, |u i| < 1) (hv : ∀ i, |v i| < 1) :
    (D : ℝ) * Real.log (1 - τ) ≤ ∑ i, Real.log (1 + τ * u i * v i) := by
  have h : ∑ _i : Fin D, Real.log (1 - τ) ≤ ∑ i, Real.log (1 + τ * u i * v i) :=
    Finset.sum_le_sum fun i _ =>
      (spin_dim_score_bounds τ (u i) (v i) h0 h1 (hu i) (hv i)).1.le
  simpa using h

/-- Mixture identity behind the "split" estimator: with `P` the free probability of the label,
free mean minus label-clamped mean is `(1 - P) * (other mean - label mean)`. -/
theorem split_identity (P El En : ℝ) :
    (P * El + (1 - P) * En) - El = (1 - P) * (En - El) := by ring

#print axioms spin_dim_score_bounds
#print axioms spin_score_lower
#print axioms split_identity
