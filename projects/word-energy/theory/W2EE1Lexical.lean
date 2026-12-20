import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp

namespace WordEnergy.E1Lexical

/-- The scalar factor used for a shared residual's radial L2 cap cannot enlarge its radius. -/
theorem radial_cap (n r : ℝ) (hn : 0 < n) (hr : 0 ≤ r) :
    n * min 1 (r/n) ≤ r := by
  by_cases h : n ≤ r
  · rw [min_eq_left ((le_div_iff₀ hn).2 (by simpa using h)), mul_one]
    exact h
  · have h' : r/n ≤ 1 := (div_le_iff₀ hn).2 (by simpa using le_of_not_ge h)
    rw [min_eq_right h']
    field_simp [hn.ne']
    exact le_rfl

/-- A bounded residual added to the existing unary field is itself bounded. -/
theorem field_bound (h d a b : ℝ) (hh : |h| ≤ a) (hd : |d| ≤ b) : |h+d| ≤ a+b :=
  le_trans (abs_add_le h d) (add_le_add hh hd)

end WordEnergy.E1Lexical
#print axioms WordEnergy.E1Lexical.radial_cap
#print axioms WordEnergy.E1Lexical.field_bound

