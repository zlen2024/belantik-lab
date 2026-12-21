import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Tactic.Positivity

namespace WordEnergy.WikilexV2

/-- Rank term increases with a positive continuous relaxation of rank. -/
theorem reciprocal_rank_derivative (r : ℝ) (hr : 0 < r) :
    HasDerivAt (fun x : ℝ => 1 - x⁻¹) (1 / r^2) r := by
  convert ((hasDerivAt_id r).inv hr.ne').const_sub 1 using 1
  all_goals simp [id, div_eq_mul_inv]

/-- A soft rank formed from nonnegative competitor contributions is at least one. -/
theorem rank_at_least_one (s : ℝ) (h : 0 ≤ s) : 1 ≤ 1+s := by
  linarith

end WordEnergy.WikilexV2
#print axioms WordEnergy.WikilexV2.reciprocal_rank_derivative
#print axioms WordEnergy.WikilexV2.rank_at_least_one


