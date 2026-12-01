import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Algebra.Order.BigOperators.GroupWithZero.Finset

/-!
# P48 critic: degenerate posteriors under an exact Bernoulli sampler (exploratory)

Source: `notes/P48_CRITIC.md` §A (critic of Pindaan 48/48a/48b/48c, spec `cef9e27`, results `6387009`).

Model: one posterior row = `n` samples, independent Bernoulli(`p`) (the ideal, exactly calibrated, tau = 1 sampler).
The P48 SE (`run_r5_thrml.chain_stats`) is the sample standard deviation of `C` chain means divided by `sqrt C`.

Proved:
* `prob_all_false`    : the all-zero sample configuration has product weight `(1-p)^n`.
* `all_false_lower`   : `1 - n p ≤ (1-p)^n` for `0 ≤ p ≤ 1` (Bernoulli inequality).
* `row4313_lower`     : for `n = 3200` (given as hypotheses `n = 3200`, `p = ...`), `p = 0.00020839` (oracle of row seed 43, t 13, post 27), `(1-p)^n ≥ 0.33`.
* `sumsq_eq_zero_iff` : the centred sum of squares of chain means is `0` iff every chain mean equals their average
                        (so SE = 0, and z = NaN, exactly when all chain means coincide, e.g. all samples 0).
* `no_degenerate_le`  : for independent rows with degeneracy probabilities `q i ∈ [0,1]`,
                        `∏ (1 - q i) ≤ exp (-∑ q i)`; with the measured `∑ q i ≈ 4.13` (Python, not Lean),
                        the probability that no row is degenerate is ≤ `exp(-4.13) ≈ 0.016`.
Not proved: that the THRML/PT+CF sampler produces i.i.d. or calibrated samples, the t-distribution tail of the
chain-mean z, the numerical value 4.13, or anything about the training trajectory.
-/

namespace WordEnergy.P48Critic

open Finset

/-- Product weight of a Bernoulli sample configuration. -/
noncomputable def weight {n : ℕ} (p : ℝ) (σ : Fin n → Bool) : ℝ := ∏ c, if σ c then p else 1 - p

theorem prob_all_false (n : ℕ) (p : ℝ) : weight p (fun _ : Fin n => false) = (1 - p) ^ n := by
  simp [weight, Finset.prod_const, Finset.card_univ, Fintype.card_fin]

theorem all_false_lower (n : ℕ) (p : ℝ) (_h0 : 0 ≤ p) (h1 : p ≤ 1) :
    1 - (n : ℝ) * p ≤ (1 - p) ^ n := by
  have h := one_add_mul_le_pow (a := -p) (by linarith) n
  have e : (1 : ℝ) + (n : ℝ) * (-p) = 1 - (n : ℝ) * p := by ring
  have e2 : (1 : ℝ) + -p = 1 - p := by ring
  rw [e, e2] at h; exact h

theorem row4313_lower (n : ℕ) (p : ℝ) (hn : n = 3200) (hp : p = 0.00020839) :
    (33 : ℝ) / 100 ≤ (1 - p) ^ n := by
  have h := all_false_lower n p (by rw [hp]; norm_num) (by rw [hp]; norm_num)
  have : (33 : ℝ) / 100 ≤ 1 - (n : ℝ) * p := by rw [hn, hp]; norm_num
  exact le_trans this h

theorem sumsq_eq_zero_iff {C : ℕ} (m : Fin C → ℝ) (μ : ℝ) :
    ∑ i, (m i - μ) ^ 2 = 0 ↔ ∀ i, m i = μ := by
  rw [Finset.sum_eq_zero_iff_of_nonneg (fun i _ => sq_nonneg _)]
  constructor
  · intro h i; have := h i (mem_univ _); nlinarith [sq_nonneg (m i - μ), pow_eq_zero_iff (n := 2) (a := m i - μ) two_ne_zero |>.mp this]
  · intro h i _; simp [h i]

theorem no_degenerate_le {R : ℕ} (q : Fin R → ℝ) (h0 : ∀ i, 0 ≤ q i) (h1 : ∀ i, q i ≤ 1) :
    ∏ i, (1 - q i) ≤ Real.exp (-∑ i, q i) := by
  rw [← Finset.sum_neg_distrib, Real.exp_sum]
  apply Finset.prod_le_prod₀
  · intro i _; linarith [h1 i]
  · intro i _; have := Real.add_one_le_exp (-q i); linarith

end WordEnergy.P48Critic

#print axioms WordEnergy.P48Critic.prob_all_false
#print axioms WordEnergy.P48Critic.all_false_lower
#print axioms WordEnergy.P48Critic.row4313_lower
#print axioms WordEnergy.P48Critic.sumsq_eq_zero_iff
#print axioms WordEnergy.P48Critic.no_degenerate_le
