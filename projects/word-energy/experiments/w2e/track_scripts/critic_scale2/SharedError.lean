import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Analysis.Calculus.Deriv.Comp
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

/-- Shared error `g` used for both wheels is a gradient in evidence space only if `g` depends on the sum. -/
theorem shared_error_potential_imp_sum (Φ g : ℝ × ℝ → ℝ)
    (h : ∀ p, HasFDerivAt Φ (g p • (ContinuousLinearMap.fst ℝ ℝ ℝ + ContinuousLinearMap.snd ℝ ℝ ℝ)) p)
    (x y : ℝ) : g (x, y) = g (x + y, 0) := by
  have line : ∀ (p v : ℝ × ℝ) (t : ℝ), HasDerivAt (fun t : ℝ => Φ (p + t • v)) (g (p + t • v) * (v.1 + v.2)) t := by
    intro p v t
    have h1 : HasDerivAt (fun t : ℝ => p + t • v) v t := by
      simpa using ((hasDerivAt_id t).smul_const v).const_add p
    have h2 := (h (p + t • v)).comp_hasDerivAt t h1
    rw [mul_add]
    simpa [Function.comp_def] using h2
  have hc : ∀ a b : ℝ, Φ (a, b) = Φ (a + b, 0) := by
    intro a b
    have hd : ∀ t : ℝ, HasDerivAt (fun t : ℝ => Φ ((a, b) + t • ((1 : ℝ), (-1 : ℝ)))) 0 t := by
      intro t; simpa using line (a, b) (1, -1) t
    have := is_const_of_deriv_eq_zero (fun t => (hd t).differentiableAt) (fun t => (hd t).deriv) 0 b
    simpa using this
  have d1 := line (x, y) (1, 0) 0
  have d2 := line (x + y, 0) (1, 0) 0
  have e : (fun t : ℝ => Φ ((x, y) + t • ((1 : ℝ), (0 : ℝ)))) = fun t : ℝ => Φ ((x + y, 0) + t • ((1 : ℝ), (0 : ℝ))) := by
    funext t
    have := hc (x + t) y
    have e2 : x + t + y = x + y + t := by ring
    rw [e2] at this
    simpa using this
  rw [e] at d1
  simpa using d1.unique d2

/-- For either binary label, the shared error and the SGNS error have the same sign. -/
theorem shared_error_sign {p q : ℝ} (hp0 : 0 < p) (hp1 : p < 1) (hq0 : 0 < q) (hq1 : q < 1) :
    0 < (p - 0) * (q - 0) ∧ 0 < (p - 1) * (q - 1) :=
  ⟨by simpa using mul_pos hp0 hq0, mul_pos_of_neg_of_neg (by linarith) (by linarith)⟩

/-- Expected shared error over labels vanishes exactly when the readout equals the label frequency. -/
theorem shared_error_fixed_point (p q : ℝ) : q * (p - 1) + (1 - q) * p = 0 ↔ p = q := by
  constructor <;> intro h <;> linarith

#print axioms shared_error_potential_imp_sum
#print axioms shared_error_sign
#print axioms shared_error_fixed_point
