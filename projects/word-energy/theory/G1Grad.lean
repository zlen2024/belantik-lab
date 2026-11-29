import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.SpecialFunctions.ExpDeriv

/-!
# G1 (Pindaan 35): derivative of a two-state log-sum-exp is the posterior-weighted derivative

Source: `notes/SENSE_MECHANISM_GATE_PROTOCOL.md` Pindaan 35 (freeze commit `689cdb0`).
For `A(θ) = log (exp (f θ) + exp (g θ))` with `f, g` differentiable at `θ`,
`A'(θ) = (exp f * f' + exp g * g') / (exp f + exp g) = r₊ f' + r₋ g'`.
Applied to `A_S` and `A_{S\j}` this gives the two-posterior gradient of the IB2 loss `A_{S\j} - A_S`.
This checks the calculus identity only, not the JAX implementation, the emission normaliser or any sampler.
-/

namespace WordEnergy.G1Grad

theorem hasDerivAt_logsumexp2 {f g : ℝ → ℝ} {f' g' θ : ℝ} (hf : HasDerivAt f f' θ) (hg : HasDerivAt g g' θ) :
    HasDerivAt (fun t => Real.log (Real.exp (f t) + Real.exp (g t)))
      ((Real.exp (f θ) * f' + Real.exp (g θ) * g') / (Real.exp (f θ) + Real.exp (g θ))) θ := by
  have hs : HasDerivAt (fun t => Real.exp (f t) + Real.exp (g t)) (Real.exp (f θ) * f' + Real.exp (g θ) * g') θ :=
    hf.exp.add hg.exp
  exact hs.log (by positivity)

/-- The loss `A_{S\j} - A_S` has derivative equal to the difference of the two posterior-weighted derivatives. -/
theorem hasDerivAt_loss {f g f₀ g₀ : ℝ → ℝ} {f' g' f₀' g₀' θ : ℝ}
    (hf : HasDerivAt f f' θ) (hg : HasDerivAt g g' θ) (hf₀ : HasDerivAt f₀ f₀' θ) (hg₀ : HasDerivAt g₀ g₀' θ) :
    HasDerivAt (fun t => Real.log (Real.exp (f₀ t) + Real.exp (g₀ t)) - Real.log (Real.exp (f t) + Real.exp (g t)))
      ((Real.exp (f₀ θ) * f₀' + Real.exp (g₀ θ) * g₀') / (Real.exp (f₀ θ) + Real.exp (g₀ θ))
        - (Real.exp (f θ) * f' + Real.exp (g θ) * g') / (Real.exp (f θ) + Real.exp (g θ))) θ :=
  (hasDerivAt_logsumexp2 hf₀ hg₀).sub (hasDerivAt_logsumexp2 hf hg)

end WordEnergy.G1Grad

#print axioms WordEnergy.G1Grad.hasDerivAt_logsumexp2
#print axioms WordEnergy.G1Grad.hasDerivAt_loss
