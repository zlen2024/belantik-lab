import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.Calculus.Deriv.Add

namespace WordEnergy.Wikilex

/-- Any-hit log partition loss: positive and negative partition sums are positive. -/
theorem any_hit_direction (A B : ℝ → ℝ) (a b t : ℝ)
    (ha : HasDerivAt A a t) (hb : HasDerivAt B b t)
    (pa : 0 < A t) (pb : 0 < B t) :
    HasDerivAt (fun x => Real.log (A x + B x) - Real.log (A x))
      ((a+b)/(A t+B t) - a/A t) t := by
  have hc : 0 < A t + B t := add_pos pa pb
  exact ((ha.add hb).log hc.ne').sub (ha.log pa.ne')

/-- Each valid positive competes against the same negative partition. -/
theorem per_positive_direction (z B : ℝ → ℝ) (a b t : ℝ)
    (hz : HasDerivAt z a t) (hb : HasDerivAt B b t) (pb : 0 < B t) :
    HasDerivAt (fun x => Real.log (Real.exp (z x) + B x) - z x)
      ((Real.exp (z t)*a+b)/(Real.exp (z t)+B t)-a) t := by
  have hp : 0 < Real.exp (z t)+B t := add_pos (Real.exp_pos _) pb
  exact ((hz.exp.add hb).log hp.ne').sub hz

end WordEnergy.Wikilex
#print axioms WordEnergy.Wikilex.any_hit_direction
#print axioms WordEnergy.Wikilex.per_positive_direction
