import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Ring

/-!
# Z1G-PT (Pindaan 33): auxiliary terms cancel from the replica-swap log ratio

Source: `notes/SENSE_MECHANISM_GATE_PROTOCOL.md` Pindaan 33 (freeze commit `24e7a7d`), fixture Z1P.1 (4).
If every rung's energy splits as `E s x = L s x + A x` with an auxiliary/leaf-leaf part `A` that does not depend on
the rung `s`, then the swap log ratio `E i x + E j y - E i y - E j x` equals the same expression in `L`. Hence the
Metropolis swap decision needs only the rung-dependent logical part. This proves the algebraic identity only; it
does not verify that the gadget couplings are rung-independent (that is a numeric fixture) nor the sampler.
-/

namespace WordEnergy.Z1GptSwap

open BigOperators

theorem swap_ratio_aux_cancel {S X : Type*} (L : S → X → ℝ) (A : X → ℝ) (i j : S) (x y : X) :
    let E := fun s z => L s z + A z
    E i x + E j y - E i y - E j x = L i x + L j y - L i y - L j x := by
  simp only; ring

/-- Same statement with a rung-independent auxiliary marginal written as a sum over auxiliary edges. -/
theorem swap_ratio_aux_sum_cancel {S X : Type*} (L : S → X → ℝ) (n : ℕ) (a : Fin n → X → ℝ) (i j : S) (x y : X) :
    let E := fun s z => L s z + ∑ t, a t z
    E i x + E j y - E i y - E j x = L i x + L j y - L i y - L j x := by
  simp only; ring

end WordEnergy.Z1GptSwap

#print axioms WordEnergy.Z1GptSwap.swap_ratio_aux_cancel
#print axioms WordEnergy.Z1GptSwap.swap_ratio_aux_sum_cancel
