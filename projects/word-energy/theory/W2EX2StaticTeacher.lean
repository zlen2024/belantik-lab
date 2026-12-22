import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Linarith

namespace WordEnergy.X2StaticTeacher

/-- A teacher cosine margin certifies student rank under given exact log-BC bounds. -/
theorem preserve (k c t u sa sb : ℝ)
    (hk : 0 < k) (ha : k*(t-1) ≤ sa) (hb : sb ≤ c*(k*(u-1)))
    (hg : c*(u-1) < t-1) : sb < sa := by
  have h := mul_lt_mul_of_pos_left hg hk
  nlinarith

/-- Norm-one vectors imply the usual Euclidean/cosine distance identity in inner-product arithmetic. -/
theorem unit_distance (dot d2 : ℝ) (h : d2 = 1 + 1 - 2*dot) :
    d2 = 2*(1-dot) := by linarith

end WordEnergy.X2StaticTeacher
#print axioms WordEnergy.X2StaticTeacher.preserve
#print axioms WordEnergy.X2StaticTeacher.unit_distance
