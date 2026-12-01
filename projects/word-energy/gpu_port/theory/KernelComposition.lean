import Mathlib.Analysis.SpecialFunctions.Log.Deriv

/-! Conditional invariance of the product law under a Gibbs, cluster-flip,
and swap scan. Each premise is a separate implementation obligation. -/
namespace GpuPort
open Finset

def step {n : ℕ} (K : Fin n → Fin n → ℝ) (μ : Fin n → ℝ) : Fin n → ℝ :=
  fun j => ∑ i, μ i * K i j

theorem scan_invariant {n : ℕ} (G C S : Fin n → Fin n → ℝ) (π : Fin n → ℝ)
    (hG : step G π = π) (hC : step C π = π) (hS : step S π = π) :
    step S (step C (step G π)) = π := by
  rw [hG, hC, hS]

end GpuPort

#print axioms GpuPort.scan_invariant
