import Mathlib.Analysis.SpecialFunctions.Log.Deriv

/-!
# GPU port: swap residual cancellation and zero padding

Two algebraic facts used by the PT+CF candidate, stated on real numbers only.

1. `swap_residual_cancel`: if the full-gadget energy of rung `i` equals its logical energy plus a residual `R` that is the SAME
   function of the state on every rung (this is what `swap_guard.py` checks coefficient by coefficient), then the log-ratio of a
   replica swap of two full gadget states equals the log-ratio computed with the logical energies alone.
2. `padding_marginal` / `padding_normalized`: a spin with zero bias and zero couplings contributes the constant factor 2 to the
   Boltzmann weight, so it does not change the normalised law of the other spins.

NOT proved: that the JAX/CUDA code computes these quantities, floating-point behaviour, RNG order, mixing, or model performance.
-/

namespace GpuPort

/-- Swap log-ratio of two states `a` (on rung 1) and `b` (on rung 2): `-E1 b - E2 a + E1 a + E2 b` for energies `E_i = L_i + R`. -/
theorem swap_residual_cancel (l1a l1b l2a l2b ra rb : ℝ) :
    -((l1b + rb) + (l2a + ra)) + ((l1a + ra) + (l2b + rb)) = -(l1b + l2a) + (l1a + l2b) := by ring

/-- Summing the weight of a zero-bias, zero-coupling spin over its two values gives twice the weight. -/
theorem padding_marginal (E : ℝ) :
    Real.exp (E + 0 * (1 : ℝ)) + Real.exp (E + 0 * (-1 : ℝ)) = 2 * Real.exp E := by
  simp [two_mul]

/-- Normalised probabilities are unchanged: `(2 a) / (2 Z) = a / Z`. -/
theorem padding_normalized (a Z : ℝ) (hZ : Z ≠ 0) : (2 * a) / (2 * Z) = a / Z := by
  field_simp

end GpuPort

#print axioms GpuPort.swap_residual_cancel
#print axioms GpuPort.padding_marginal
#print axioms GpuPort.padding_normalized
