import Mathlib.Analysis.SpecialFunctions.Log.Deriv

/-!
# P38 critic: the first step of a freshly initialised Adam is a sign step

Source: P38 (Pindaan 38, `notes/SENSE_MECHANISM_GATE_PROTOCOL.md`, freeze `f151dc8`), hybrid/twin arm:
`optax.adam(1e-2)` re-initialised at θ_s (m₀ = v₀ = 0), no clipping. optax `scale_by_adam` (eps_root = 0):
  m₁ = (1-β₁) g,  v₁ = (1-β₂) g²,  m̂ = m₁/(1-β₁),  v̂ = v₁/(1-β₂),  Δ = -lr · m̂ / (√v̂ + ε).
Claims (real arithmetic only; nothing here is about JAX floats, optax code, or the loss surface):
1. `adam_first_step`: Δ = -lr · g/(|g| + ε) per coordinate.
2. `adam_first_step_abs_le`: |Δ| ≤ lr for ε ≥ 0, lr ≥ 0.
3. `adam_first_step_eps0`: with ε = 0 and g ≠ 0, |Δ| = lr exactly (independent of |g|).
4. `sign_step_sq_norm`: with ε = 0 the squared update norm is lr² · #{i | gᵢ ≠ 0}, i.e. it depends
   only on how many coordinates have a non-zero gradient, not on how large the gradient is.
-/

namespace WordEnergy.P38Critic

theorem adam_first_step {β₁ β₂ lr g ε : ℝ} (h₁ : β₁ ≠ 1) (h₂ : β₂ ≠ 1) :
    -lr * (((1 - β₁) * g) / (1 - β₁)) / (Real.sqrt (((1 - β₂) * g ^ 2) / (1 - β₂)) + ε)
      = -lr * g / (|g| + ε) := by
  have a : (1 - β₁) ≠ 0 := sub_ne_zero.mpr (Ne.symm h₁)
  have b : (1 - β₂) ≠ 0 := sub_ne_zero.mpr (Ne.symm h₂)
  rw [mul_div_cancel_left₀ g a, mul_div_cancel_left₀ (g ^ 2) b, Real.sqrt_sq_eq_abs]

theorem adam_first_step_abs_le {lr g ε : ℝ} (hlr : 0 ≤ lr) (hε : 0 ≤ ε) :
    |(-lr * g / (|g| + ε))| ≤ lr := by
  rcases eq_or_ne g 0 with rfl | hg
  · simp [hlr]
  · have hpos : 0 < |g| + ε := by have := abs_pos.mpr hg; linarith
    rw [abs_div, abs_of_pos hpos, div_le_iff₀ hpos, abs_mul, abs_neg, abs_of_nonneg hlr]
    nlinarith [abs_nonneg g]

theorem adam_first_step_eps0 {lr g : ℝ} (hlr : 0 ≤ lr) (hg : g ≠ 0) :
    |(-lr * g / (|g| + 0))| = lr := by
  have hp : 0 < |g| := abs_pos.mpr hg
  rw [add_zero, abs_div, abs_abs, abs_mul, abs_neg, abs_of_nonneg hlr, mul_div_assoc, div_self hp.ne', mul_one]

theorem sign_step_sq_norm {n : ℕ} (lr : ℝ) (g : Fin n → ℝ) :
    ∑ i, (lr * g i / |g i|) ^ 2 = lr ^ 2 * ((Finset.univ.filter (fun i => g i ≠ 0)).card : ℝ) := by
  have h : ∀ i, (lr * g i / |g i|) ^ 2 = if g i ≠ 0 then lr ^ 2 else 0 := by
    intro i
    by_cases hg : g i = 0
    · simp [hg]
    · simp only [ne_eq, hg, not_false_eq_true, ite_true]
      have hp : 0 < |g i| := abs_pos.mpr hg
      rw [div_pow, mul_pow, sq_abs, mul_div_assoc, div_self (pow_ne_zero 2 hg), mul_one]
  rw [Finset.sum_congr rfl (fun i _ => h i), Finset.sum_ite, Finset.sum_const_zero, add_zero,
    Finset.sum_const, nsmul_eq_mul, mul_comm]

/-! Specification sanity: a non-trivial instance (β₁ = .9, β₂ = .999, g = -3, ε = 0 gives +lr). -/
example : -(1/100 : ℝ) * (-3) / (|(-3 : ℝ)| + 0) = 1/100 := by norm_num [abs_of_neg]

end WordEnergy.P38Critic

#print axioms WordEnergy.P38Critic.adam_first_step
#print axioms WordEnergy.P38Critic.adam_first_step_abs_le
#print axioms WordEnergy.P38Critic.adam_first_step_eps0
#print axioms WordEnergy.P38Critic.sign_step_sq_norm
