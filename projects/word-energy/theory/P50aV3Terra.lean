import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Linarith

-- A per-bin average can equal a target even when a pointwise rate exceeds it.
theorem average_does_not_bound_pointwise (u : ℚ) (hu : 0 < u) :
    (0 + 2*u)/2 = u ∧ u < 2*u := by
  constructor <;> linarith

-- Conservative rounded CP upper bound multiplied by the G4 family size.
theorem family_arithmetic : (43200 : ℚ) * (211 / 1000000000) < 1 / 100 := by
  norm_num

#print axioms average_does_not_bound_pointwise
#print axioms family_arithmetic
