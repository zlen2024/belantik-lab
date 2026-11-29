import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

/-!
# R5 (Pindaan 23): an h-dependent term on a single binary spin is an affine field

Source: `notes/SENSE_MECHANISM_GATE_PROTOCOL.md` §R5.1 and §R5.5 (freeze commit `e64a41f`);
code `scripts/run_r5_thrml.py::mapping`.

The IB2 joint for one window contains the term `-k * log Z_w(h)`, which depends on the selector spin `h ∈ {-1, +1}`
only. Any function `f` on `{-1, +1}` equals `α h + γ` there, with `α = (f 1 - f (-1)) / 2` and
`γ = (f 1 + f (-1)) / 2`. The constant `γ` cancels in normalised probabilities, so the term becomes the extra bias
`Δ = -(k/2) (log Z(+1) - log Z(-1))` on `h`.

This file proves the arithmetic identity and the specialised bias formula only. It does not verify the sampler,
the JAX code, or how `log Z` is computed.
-/

namespace WordEnergy.R5Mapping

/-- Any real function of a spin `h ∈ {-1, 1}` is affine in `h` on that set. -/
theorem spin_function_affine (f : ℝ → ℝ) (h : ℝ) (hh : h = 1 ∨ h = -1) :
    f h = ((f 1 - f (-1)) / 2) * h + (f 1 + f (-1)) / 2 := by
  rcases hh with rfl | rfl <;> ring

/-- The emission-normaliser term `-k log Z(h)` equals the bias `Δ h` plus an `h`-independent constant. -/
theorem normaliser_as_bias (k Zp Zm : ℝ) (h : ℝ) (hh : h = 1 ∨ h = -1) :
    -k * (if h = 1 then Real.log Zp else Real.log Zm)
      = (-(k / 2) * (Real.log Zp - Real.log Zm)) * h + (-(k / 2) * (Real.log Zp + Real.log Zm)) := by
  rcases hh with rfl | rfl
  · simp; ring
  · have : (-1 : ℝ) ≠ 1 := by norm_num
    simp [this]; ring

/-- Constants cancel in the two-state posterior: adding `γ` to both log-weights leaves the log-odds unchanged. -/
theorem logodds_shift_invariant (wp wm γ : ℝ) : (wp + γ) - (wm + γ) = wp - wm := by ring

end WordEnergy.R5Mapping

#print axioms WordEnergy.R5Mapping.spin_function_affine
#print axioms WordEnergy.R5Mapping.normaliser_as_bias
#print axioms WordEnergy.R5Mapping.logodds_shift_invariant
