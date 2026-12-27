import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Tactic.Ring

/-- weight of one configuration of M ring copies: evidence R on copies that are up, bond K -/
noncomputable def ringW {M : ℕ} [NeZero M] (R : Fin M → ℝ) (K : ℝ) (y : Fin M → Bool) : ℝ :=
  (∏ m, if y m then R m else 1) * ∏ m, Real.exp (if y m = y (m + 1) then K else -K)

/-- Odds of the two all-equal sectors equal the SGNS odds for every K. -/
theorem sector_odds {M : ℕ} [NeZero M] (R : Fin M → ℝ) (K : ℝ) :
    ringW R K (fun _ => true) / ringW R K (fun _ => false) = ∏ m, R m := by
  have h : (∏ _m : Fin M, Real.exp K) ≠ 0 := Finset.prod_ne_zero_iff.mpr fun _ _ => (Real.exp_pos K).ne'
  simp only [ringW, if_true, Bool.false_eq_true, if_false, Finset.prod_const_one, one_mul]
  exact mul_div_cancel_right₀ _ h

#print axioms sector_odds
