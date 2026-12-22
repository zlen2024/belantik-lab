import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

namespace WordEnergy.WikilexDynamic

/-- If every omitted item's score is bounded above by c times its quadratic score,
    a strict threshold separates every selected item from every omitted item. -/
theorem prune_safe (c q qBound eps s threshold : ℝ)
    (hc : 0 ≤ c) (hq : q ≤ qBound + eps)
    (hs : s ≤ c*q) (ht : c*(qBound+eps) < threshold) :
    s < threshold := by
  exact lt_of_le_of_lt (le_trans hs (mul_le_mul_of_nonneg_left hq hc)) ht

/-- Aggregate coordinate score upper bounds retain their direction with a nonnegative factor. -/
theorem summed_bound {ι : Type} (I : Finset ι) (s q : ι → ℝ) (c : ℝ)
    (h : ∀ i ∈ I, s i ≤ c * q i) :
    ∑ i ∈ I, s i ≤ c * ∑ i ∈ I, q i := by
  rw [Finset.mul_sum]
  exact Finset.sum_le_sum h

/-- The elementary logarithm bound used in the exact log-BC upper bound. -/
theorem log1p_lower (u : ℝ) (hu : 0 ≤ u) :
    u/(1+u) ≤ Real.log (1+u) := by
  have hp : 0 < 1+u := by linarith
  have h := Real.one_sub_inv_le_log_of_pos hp
  convert h using 1
  field_simp [hp.ne']
  <;> ring
end WordEnergy.WikilexDynamic
#print axioms WordEnergy.WikilexDynamic.prune_safe
#print axioms WordEnergy.WikilexDynamic.summed_bound

#print axioms WordEnergy.WikilexDynamic.log1p_lower

