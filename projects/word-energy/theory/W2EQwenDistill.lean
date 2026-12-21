import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Ring

namespace WordEnergy.QwenDistill

/-- Unnormalized geometric mean of the two spin masses equals the mass at the averaged field. -/
theorem midpoint_mass (a b s : ℝ) :
    Real.exp (a*s/2) * Real.exp (b*s/2) = Real.exp (((a+b)/2)*s) := by
  rw [← Real.exp_add]
  congr 1; ring

/-- The two symmetric score terms cannot produce an asymmetric pair score. -/
theorem midpoint_symmetric (Z : ℝ → ℝ) (a b : ℝ) :
    Z ((a+b)/2) - (Z a + Z b)/2 = Z ((b+a)/2) - (Z b + Z a)/2 := by
  rw [add_comm a b, add_comm (Z a) (Z b)]

end WordEnergy.QwenDistill
#print axioms WordEnergy.QwenDistill.midpoint_mass
#print axioms WordEnergy.QwenDistill.midpoint_symmetric

