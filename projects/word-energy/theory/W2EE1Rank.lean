import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Ring

namespace WordEnergy.E1Rank
open scoped BigOperators

/-- The directional derivative of the full single-positive listwise log-softmax loss.
    z includes the fixed negative margin and temperature scaling. -/
theorem listwise_direction {n : ℕ} (p : Fin n) (z : Fin n → ℝ → ℝ)
    (dz : Fin n → ℝ) (t : ℝ) (h : ∀ j, HasDerivAt (z j) (dz j) t) :
    HasDerivAt (fun x => Real.log (∑ j, Real.exp (z j x)) - z p x)
      ((∑ j, Real.exp (z j t) * dz j) / (∑ j, Real.exp (z j t)) - dz p) t := by
  have hs : HasDerivAt (fun x => ∑ j, Real.exp (z j x))
      (∑ j, Real.exp (z j t) * dz j) t := by
    apply HasDerivAt.fun_sum
    intro j _
    exact (h j).exp
  have hpos : 0 < ∑ j, Real.exp (z j t) := by
    exact Finset.sum_pos (fun j _ => Real.exp_pos _) ⟨p, Finset.mem_univ _⟩
  convert (hs.log hpos.ne').sub (h p) using 1

end WordEnergy.E1Rank
#print axioms WordEnergy.E1Rank.listwise_direction
