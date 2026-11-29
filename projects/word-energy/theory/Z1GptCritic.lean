import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# Z1G-PT critic (Pindaan 33): auxiliary-spin marginal of one gadget edge

Source: `scripts/run_z1g.py::gadget` (frozen code reused by `scripts/run_z1gpt.py`). A leaf-leaf edge `(x, y)` with
coupling `J = σ c` (`σ = ±1`, `c = |J| ≥ 0`) is replaced by an auxiliary spin `t` with edges `(x,t)` weight `a`
and `(t,y)` weight `σ a`, where `a = ½ arcosh(exp(2|J|))`, i.e. `cosh (2a) = exp (2c)`.

Claim checked here: summing the auxiliary spin out gives
`exp(a x + σ a y) + exp(-(a x + σ a y)) = 2 e^{c} e^{σ c x y}` for `x, y ∈ {±1}`,
so the gadget's logical marginal equals the original edge factor `e^{J x y}` up to the constant `2 e^{|J|}`,
which depends only on `|J|` (rung-independent because leaf-leaf `J` does not depend on κ; numeric fixture 1).

Assumptions encoded: spins are `±1` reals; `a` is given through `cosh (2a) = exp (2c)` (the `arcosh` step is not
formalised). This does NOT verify the sampler, the mixing rate, the code's sign convention, or any measurement.
-/

namespace WordEnergy.Z1GptCritic

theorem aux_marginal (c a σ x y : ℝ) (ha : Real.cosh (2 * a) = Real.exp (2 * c))
    (hσ : σ = 1 ∨ σ = -1) (hx : x = 1 ∨ x = -1) (hy : y = 1 ∨ y = -1) :
    Real.exp (a * x + σ * a * y) + Real.exp (-(a * x + σ * a * y))
      = 2 * Real.exp c * Real.exp (σ * c * x * y) := by
  have hc2 : Real.exp (2 * a) + Real.exp (-(2 * a)) = 2 * (Real.exp c * Real.exp c) := by
    have h := ha; rw [Real.cosh_eq] at h
    rw [← Real.exp_add, ← two_mul]; linarith
  have h0 : 2 * Real.exp c * Real.exp (-c) = 2 := by
    rw [mul_assoc, ← Real.exp_add]; simp
  rcases hσ with rfl | rfl <;> rcases hx with rfl | rfl <;> rcases hy with rfl | rfl
  all_goals first
    | (have e1 : a * 1 + 1 * a * 1 = 2 * a := by ring
       have e2 : 1 * c * 1 * 1 = c := by ring
       rw [e1, e2]; linarith)
    | (have e1 : a * -1 + 1 * a * -1 = -(2 * a) := by ring
       have e2 : 1 * c * -1 * -1 = c := by ring
       rw [e1, e2, neg_neg]; linarith)
    | (have e1 : a * 1 + -1 * a * -1 = 2 * a := by ring
       have e2 : -1 * c * 1 * -1 = c := by ring
       rw [e1, e2]; linarith)
    | (have e1 : a * -1 + -1 * a * 1 = -(2 * a) := by ring
       have e2 : -1 * c * -1 * 1 = c := by ring
       rw [e1, e2, neg_neg]; linarith)
    | (have e1 : ∀ u : ℝ, u = 0 → Real.exp u + Real.exp (-u) = 2 := by
         intro u hu; subst hu; norm_num
       rw [e1 _ (by ring)]
       have e2 : ∀ v : ℝ, v = -c → 2 * Real.exp c * Real.exp v = 2 := by
         intro v hv; subst hv; exact h0
       rw [e2 _ (by ring)])

/-- Ratio form: the marginal factor for an aligned pair over an anti-aligned pair is `exp (2c)`, i.e. `e^{2|J|}`. -/
theorem aux_marginal_ratio (c a : ℝ) (ha : Real.cosh (2 * a) = Real.exp (2 * c)) :
    (Real.exp (2 * a) + Real.exp (-(2 * a))) / (Real.exp 0 + Real.exp (-0)) = Real.exp (2 * c) := by
  rw [← ha, Real.cosh_eq]; simp; ring

end WordEnergy.Z1GptCritic

#print axioms WordEnergy.Z1GptCritic.aux_marginal
#print axioms WordEnergy.Z1GptCritic.aux_marginal_ratio
