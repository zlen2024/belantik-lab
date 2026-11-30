import Mathlib.Analysis.SpecialFunctions.Log.Deriv

/-!
# G3 (Pindaan 37): posterior error enters a binary-posterior gradient linearly

Source: `notes/SENSE_MECHANISM_GATE_PROTOCOL.md` Pindaan 37 (freeze commit `421eac9`).
For a binary latent `h` with posterior weights `r₀ + r₁ = 1` and an estimate `r̂₀ + r̂₁ = 1`,
the posterior-weighted vectors differ by `(r̂₀ - r₀) (v₀ - v₁)`. With `v` a gradient coordinate
(or its projection on a direction) this is the basis of the MCSE propagation used in G3.
It does not prove mixing, unbiasedness of parallel tempering, or anything about the JAX code.
-/

namespace WordEnergy.G3Linear

theorem binary_weighted_diff {r₀ r₁ s₀ s₁ v₀ v₁ : ℝ} (hr : r₀ + r₁ = 1) (hs : s₀ + s₁ = 1) :
    (s₀ * v₀ + s₁ * v₁) - (r₀ * v₀ + r₁ * v₁) = (s₀ - r₀) * (v₀ - v₁) := by
  have e1 : r₁ = 1 - r₀ := by linarith
  have e2 : s₁ = 1 - s₀ := by linarith
  subst e1; subst e2; ring

/-- Minibatch version: a weighted sum of such terms (coefficients `c i`) is linear in the posterior errors. -/
theorem weighted_sum_diff {n : ℕ} (c r s v₀ v₁ : Fin n → ℝ) :
    (∑ i, c i * (s i * v₀ i + (1 - s i) * v₁ i)) - (∑ i, c i * (r i * v₀ i + (1 - r i) * v₁ i))
      = ∑ i, c i * (s i - r i) * (v₀ i - v₁ i) := by
  rw [← Finset.sum_sub_distrib]; refine Finset.sum_congr rfl (fun i _ => ?_); ring

end WordEnergy.G3Linear
