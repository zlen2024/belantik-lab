import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
/-! Two hubs, evidence odds A, B > 0, q = exp(2K). Odds that hub 1 is +1:
 A*(q*B+1)/(B+q)  (weights: ++ ABq, +- A, -+ B, -- q, common factor removed). -/
noncomputable def hubOdds (A B q : ℝ) : ℝ := A * (q * B + 1) / (B + q)

/-- The formula is the ratio of the summed Ising weights with coupling K. -/
theorem hubOdds_from_weights (A B K : ℝ) (hB : 0 < B) :
    (A * B * Real.exp K + A * Real.exp (-K)) / (B * Real.exp (-K) + Real.exp K)
      = hubOdds A B (Real.exp (2 * K)) := by
  have h2 : Real.exp (2 * K) = Real.exp K * Real.exp K := by rw [← Real.exp_add]; ring_nf
  have hk := Real.exp_pos K
  unfold hubOdds
  rw [Real.exp_neg, h2]
  field_simp

/-- K = 0: the other wheel's evidence has no effect. -/
theorem no_sharing (A B : ℝ) (hB : 0 < B) : hubOdds A B 1 = A := by
  unfold hubOdds; have : B + 1 ≠ 0 := by positivity
  field_simp

/-- K > 0 (q > 1): more evidence in wheel 2 strictly raises the odds of hub 1. -/
theorem sharing (A B B' q : ℝ) (hA : 0 < A) (hB : 0 < B) (h : B < B') (hq : 1 < q) :
    hubOdds A B q < hubOdds A B' q := by
  unfold hubOdds
  have h1 : 0 < B + q := by linarith
  have h2 : 0 < B' + q := by linarith
  rw [div_lt_div_iff₀ h1 h2]
  have : 0 < A * ((q ^ 2 - 1) * (B' - B)) := by
    apply mul_pos hA; apply mul_pos <;> nlinarith
  nlinarith
#print axioms hubOdds_from_weights
#print axioms no_sharing
#print axioms sharing
