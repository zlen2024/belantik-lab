import Mathlib.Algebra.Module.LinearMap.Basic
import Mathlib.Algebra.Module.Pi
import Mathlib.Algebra.Module.BigOperators
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Algebra.BigOperators.Group.Finset.Basic

namespace WordEnergy.WikilexContext
open scoped BigOperators

/-- A fixed linear projection commutes with a finite centered context average. -/
theorem project_side {ι : Type} (s : Finset ι)
    (h : ι → Fin 900 → ℝ) (μ : Fin 900 → ℝ)
    (P : (Fin 900 → ℝ) →ₗ[ℝ] (Fin 64 → ℝ)) :
    P ((s.card : ℝ)⁻¹ • ∑ i ∈ s, (h i - μ)) =
      (s.card : ℝ)⁻¹ • ∑ i ∈ s, P (h i - μ) := by
  simp only [map_smul, map_sum]

end WordEnergy.WikilexContext
#print axioms WordEnergy.WikilexContext.project_side

