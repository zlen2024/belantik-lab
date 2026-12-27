import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp

/-- If the summed-out auxiliaries of the clamped gadget give weight `C * exp (J s t)` (C > 0, independent of s, t),
the normalised law of (s,t) with fields h, g equals that of one direct edge J. Spins are Bool with values ±1. -/
def sgn (b : Bool) : ℝ := if b then 1 else -1

noncomputable def law (W : Bool → Bool → ℝ) (h g : ℝ) (s t : Bool) : ℝ :=
  W s t * Real.exp (h * sgn s + g * sgn t) / ∑ a : Bool, ∑ b : Bool, W a b * Real.exp (h * sgn a + g * sgn b)

theorem direct_edge_same_law (aux : Bool → Bool → ℝ) (C J h g : ℝ) (hC : 0 < C)
    (haux : ∀ s t, aux s t = C * Real.exp (J * sgn s * sgn t)) (s t : Bool) :
    law aux h g s t = law (fun a b => Real.exp (J * sgn a * sgn b)) h g s t := by
  have hs : (∑ a : Bool, ∑ b : Bool, aux a b * Real.exp (h * sgn a + g * sgn b))
      = C * ∑ a : Bool, ∑ b : Bool, Real.exp (J * sgn a * sgn b) * Real.exp (h * sgn a + g * sgn b) := by
    simp only [haux, Finset.mul_sum, mul_assoc]
  unfold law
  rw [hs, haux, mul_assoc, mul_div_mul_left _ _ hC.ne']

/-- Swapped replica: site t holds g, site b holds h; the law of (b, t) is the same. -/
theorem swapped_replica (J h g : ℝ) (s t : Bool) :
    law (fun a b => Real.exp (J * sgn a * sgn b)) g h t s = law (fun a b => Real.exp (J * sgn a * sgn b)) h g s t := by
  have e : ∀ a b : Bool, Real.exp (J * sgn b * sgn a) * Real.exp (g * sgn b + h * sgn a)
      = Real.exp (J * sgn a * sgn b) * Real.exp (h * sgn a + g * sgn b) := by
    intro a b
    rw [show J * sgn b * sgn a = J * sgn a * sgn b by ring, show g * sgn b + h * sgn a = h * sgn a + g * sgn b by ring]
  unfold law
  rw [Finset.sum_comm]
  simp only [e]

#print axioms direct_edge_same_law
#print axioms swapped_replica
