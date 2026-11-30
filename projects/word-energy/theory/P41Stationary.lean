import Mathlib.Analysis.SpecialFunctions.Log.Deriv

/-!
# P41 (Pindaan 41): a chain started at its stationary law stays there

Source: `notes/SENSE_MECHANISM_GATE_PROTOCOL.md` Pindaan 41 (freeze commit `222b337`), §1.
For a finite state space and a transition matrix `P`, the law after one step is `μ ↦ (j ↦ ∑ i, μ i * P i j)`.
If `π` is invariant (`step P π = π`) then the law after any number of steps is `π`, so any expectation
(for example the marginal `r(h=+1)`) computed from the time-`n` law equals its stationary value.
This is a statement about exact laws; it does not prove that the THRML kernel or the PT swap preserves `π`
(that is a property of the implementation), nor anything about Monte-Carlo error or the SE estimator.
-/

namespace WordEnergy.P41Stationary

open Finset

variable {m : ℕ}

/-- Law after one step of the transition matrix `P`. -/
def step (P : Fin m → Fin m → ℝ) (μ : Fin m → ℝ) : Fin m → ℝ := fun j => ∑ i, μ i * P i j

theorem stationary_iterate (P : Fin m → Fin m → ℝ) (π : Fin m → ℝ) (h : step P π = π) (n : ℕ) :
    (step P)^[n] π = π :=
  Function.iterate_fixed h n

/-- Expectation of any observable `f` under the time-`n` law equals its stationary expectation. -/
theorem stationary_expectation (P : Fin m → Fin m → ℝ) (π f : Fin m → ℝ) (h : step P π = π) (n : ℕ) :
    ∑ j, (step P)^[n] π j * f j = ∑ j, π j * f j := by
  rw [stationary_iterate P π h n]

/-- Composition of two kernels that both preserve `π` (e.g. a Gibbs sweep followed by a PT swap move) preserves `π`. -/
theorem comp_preserves (P₁ P₂ : Fin m → Fin m → ℝ) (π : Fin m → ℝ) (h₁ : step P₁ π = π) (h₂ : step P₂ π = π) :
    step P₂ (step P₁ π) = π := by
  rw [h₁, h₂]

end WordEnergy.P41Stationary

#print axioms WordEnergy.P41Stationary.stationary_iterate
#print axioms WordEnergy.P41Stationary.stationary_expectation
#print axioms WordEnergy.P41Stationary.comp_preserves
