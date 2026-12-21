import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace WordEnergy.LexSubTeacher

/-- A single symmetric score pays unavoidable squared error for asymmetric teacher targets. -/
theorem symmetric_error (x y z : ℝ) :
    (z-x)^2+(z-y)^2 = 2*(z-(x+y)/2)^2 + (x-y)^2/2 := by ring

/-- Strict cyclic preferences cannot all be represented by symmetric affinity. -/
theorem symmetric_no_cycle {α : Type*} (S : α → α → ℝ)
    (h : ∀ i j, S i j = S j i) (a b c : α)
    (h₁ : S a c < S a b) (h₂ : S b a < S b c) :
    ¬ S c b < S c a := by
  rw [h a c, h a b] at h₁
  rw [h b c] at h₂
  exact not_lt_of_ge (le_of_lt (lt_trans h₁ h₂))

/-- A nonnegative reranking boost cannot move a lower unboosted tail above the head. -/
theorem sparse_boost_tail (tail head bump : ℝ) (h : tail < head) (hb : 0 ≤ bump) :
    tail < head+bump := by linarith

end WordEnergy.LexSubTeacher
#print axioms WordEnergy.LexSubTeacher.symmetric_error
#print axioms WordEnergy.LexSubTeacher.symmetric_no_cycle
#print axioms WordEnergy.LexSubTeacher.sparse_boost_tail
