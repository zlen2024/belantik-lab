import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith

/-!
# R5b (Pindaan 24): detailed balance of a symmetric replica swap

Source: `notes/SENSE_MECHANISM_GATE_PROTOCOL.md` §R5b.1 (freeze commit `f3aa70e`), `scripts/run_r5b_pt.py::accept_prob`;
identity proposed in `notes/TERRA_R5_REVIEW.md` §4.

Let `a > 0` be the unnormalised product weight `exp(-E_i(x) - E_j(y))` of the current pair and `b > 0` that of the
swapped pair `exp(-E_i(y) - E_j(x))`. Metropolis accepts the swap with `min 1 (b / a)`. The accepted probability flux
`a * min 1 (b / a)` equals the reverse flux `b * min 1 (a / b)`, so the swap kernel leaves the product distribution
invariant. This file proves that identity only; it does not verify the sampler, the sweep kernels or the code.
-/

namespace WordEnergy.R5bSwap

theorem swap_detailed_balance (a b : ℝ) (ha : 0 < a) (hb : 0 < b) :
    a * min 1 (b / a) = b * min 1 (a / b) := by
  rcases le_total a b with h | h
  · have h1 : 1 ≤ b / a := by rw [le_div_iff₀ ha]; linarith
    have h2 : a / b ≤ 1 := by rw [div_le_iff₀ hb]; linarith
    rw [min_eq_left h1, min_eq_right h2]; field_simp
  · have h1 : b / a ≤ 1 := by rw [div_le_iff₀ ha]; linarith
    have h2 : 1 ≤ a / b := by rw [le_div_iff₀ hb]; linarith
    rw [min_eq_right h1, min_eq_left h2]; field_simp

end WordEnergy.R5bSwap

#print axioms WordEnergy.R5bSwap.swap_detailed_balance
