import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace WordEnergy.X2StaticLarge

/-- If discarded dot-product magnitude is bounded, renormalization has a separate error term. -/
theorem compressed_cosine_error (original compressed r discarded δ : ℝ)
    (heq : original = r * compressed + discarded)
    (hc : |compressed| ≤ 1) (hd : |discarded| ≤ δ) :
    |compressed-original| ≤ |1-r|+δ := by
  have h₁ : compressed-original = (1-r)*compressed - discarded := by rw [heq]; ring
  rw [h₁]
  calc
    |(1-r)*compressed-discarded| ≤ |(1-r)*compressed|+|discarded| := by simpa using (abs_sub_le ((1-r)*compressed) 0 discarded)
    _ = |1-r| * |compressed|+|discarded| := by rw [abs_mul]
    _ ≤ |1-r| * 1+δ := add_le_add (mul_le_mul_of_nonneg_left hc (abs_nonneg _)) hd
    _ = |1-r|+δ := by ring

/-- Two scores preserve their ordering if their original margin exceeds both approximation errors. -/
theorem rank_margin (a b sa sb ε : ℝ)
    (ha : |sa-a| ≤ ε) (hb : |sb-b| ≤ ε)
    (hm : 2*ε < a-b) : sb < sa := by
  have h1 := (abs_le.mp ha).1
  have h2 := (abs_le.mp hb).2
  linarith

end WordEnergy.X2StaticLarge
#print axioms WordEnergy.X2StaticLarge.compressed_cosine_error
#print axioms WordEnergy.X2StaticLarge.rank_margin

