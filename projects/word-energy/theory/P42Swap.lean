import Mathlib.Analysis.SpecialFunctions.Log.Deriv

/-!
# P42 (Pindaan 42): the Metropolis swap identity

Source: `notes/SENSE_MECHANISM_GATE_PROTOCOL.md` Pindaan 42 (§1, F4).
For a PT swap between replicas with joint weights `a = π_i(x) π_j(y)` (before) and `b = π_i(y) π_j(x)` (after),
the Metropolis acceptance `min(1, b/a)` gives the flow `a · min(1, b/a)`, which equals the reverse flow
`b · min(1, a/b)` (detailed balance), so the swap move preserves the product law.
This is an identity about positive reals; it does not check the THRML kernel, the energies used in code, or the RNG.
-/

namespace WordEnergy.P42Swap

theorem mh_swap (a b : ℝ) (ha : 0 < a) (hb : 0 < b) : a * min 1 (b / a) = b * min 1 (a / b) := by
  rcases le_total a b with h | h
  · rw [min_eq_left ((one_le_div ha).mpr h), min_eq_right ((div_le_one hb).mpr h)]
    field_simp
  · rw [min_eq_right ((div_le_one ha).mpr h), min_eq_left ((one_le_div hb).mpr h)]
    field_simp

/-- Equivalently, the symmetric form `min(a, b)` of the flow. -/
theorem mh_flow_min (a b : ℝ) (ha : 0 < a) : a * min 1 (b / a) = min a b := by
  rw [mul_min_of_nonneg _ _ ha.le, mul_one, mul_div_cancel₀ _ ha.ne']

end WordEnergy.P42Swap

#print axioms WordEnergy.P42Swap.mh_swap
#print axioms WordEnergy.P42Swap.mh_flow_min
