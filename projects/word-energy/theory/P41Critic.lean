import Mathlib.Analysis.SpecialFunctions.Log.Deriv

/-!
# P41 critic: chains frozen in their initial basin (exploratory, post hoc)

Source: `notes/P41_CRITIC.md` §1 (critic of Pindaan 41, freeze `222b337`, results `b9f0d12`).

Model ("frozen basins"): `C` chains, chain `c` is in basin B (`σ c = true`) independently with probability `m`
(exact stationary init), else in basin A; it stays there for the whole run and its chain mean is `x (σ c)`
(`x true = r_B`, `x false = r_A`, within-basin Monte-Carlo noise ignored). The estimate is the average of chain means.

Proved (exact finite sums over `σ : Fin C → Bool` with product weights):
* `weight_total`     : the product weights sum to 1.
* `marginal_mean`    : each chain mean has expectation `m r_B + (1-m) r_A` (= the stationary value `r`).
* `estimate_unbiased`: the average of the `C` chain means has expectation `m r_B + (1-m) r_A` (for `C ≥ 1`).
* `prob_no_B`        : the configuration with no chain in B has weight `(1-m)^C`.
* `no_B_error_lower` : if no chain is in B and the estimate is within `ε` of `r_A`, then
                       `|est - r| ≥ m |r_B - r_A| - ε`  where `r = m r_B + (1-m) r_A`.
Not proved: that the THRML kernel keeps chains frozen, anything about swaps, the SE estimator, or within-basin mixing.
-/

namespace WordEnergy.P41Critic

open Finset

variable {C : ℕ}

/-- Product weight of a basin configuration. -/
noncomputable def weight (m : ℝ) (σ : Fin C → Bool) : ℝ := ∏ c, if σ c then m else 1 - m

/-- Average of chain means. -/
noncomputable def est (x : Bool → ℝ) (σ : Fin C → Bool) : ℝ := (∑ c, x (σ c)) / C

lemma sum_pi_bool (g : Fin C → Bool → ℝ) : ∑ σ : Fin C → Bool, ∏ c, g c (σ c) = ∏ c, ∑ b, g c b := by
  rw [← Finset.sum_prod_piFinset (univ : Finset Bool) g, Fintype.piFinset_univ]

theorem weight_total (m : ℝ) : ∑ σ : Fin C → Bool, weight m σ = 1 := by
  unfold weight
  rw [sum_pi_bool (fun _ b => if b then m else 1 - m)]
  simp

theorem marginal_mean (m : ℝ) (x : Bool → ℝ) (c : Fin C) :
    ∑ σ : Fin C → Bool, weight m σ * x (σ c) = m * x true + (1 - m) * x false := by
  classical
  have h : ∀ σ : Fin C → Bool, weight m σ * x (σ c) =
      ∏ i, ((if σ i then m else 1 - m) * (if i = c then x (σ i) else 1)) := by
    intro σ
    unfold weight
    rw [Finset.prod_mul_distrib, Finset.prod_ite_eq' univ c (fun i => x (σ i))]
    simp
  rw [Finset.sum_congr rfl (fun σ _ => h σ)]
  rw [sum_pi_bool (fun i b => (if b then m else 1 - m) * (if i = c then x b else 1))]
  have h2 : ∀ i : Fin C, (∑ b : Bool, (if b then m else 1 - m) * (if i = c then x b else 1)) =
      if i = c then m * x true + (1 - m) * x false else 1 := by
    intro i
    by_cases hi : i = c
    · simp [hi]
    · simp [hi]
  rw [Finset.prod_congr rfl (fun i _ => h2 i), Finset.prod_ite_eq' univ c]
  simp

theorem estimate_unbiased (hC : 0 < C) (m : ℝ) (x : Bool → ℝ) :
    ∑ σ : Fin C → Bool, weight m σ * est x σ = m * x true + (1 - m) * x false := by
  unfold est
  have hC' : (C : ℝ) ≠ 0 := by exact_mod_cast hC.ne'
  calc ∑ σ : Fin C → Bool, weight m σ * ((∑ c, x (σ c)) / C)
      = (∑ c : Fin C, ∑ σ : Fin C → Bool, weight m σ * x (σ c)) * (C : ℝ)⁻¹ := by
        simp_rw [div_eq_mul_inv, Finset.sum_mul, Finset.mul_sum, mul_assoc]
        exact Finset.sum_comm
    _ = (∑ _c : Fin C, (m * x true + (1 - m) * x false)) * (C : ℝ)⁻¹ := by
        rw [Finset.sum_congr rfl (fun c _ => marginal_mean m x c)]
    _ = m * x true + (1 - m) * x false := by
        rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
        field_simp

theorem prob_no_B (m : ℝ) : weight m (fun _ : Fin C => false) = (1 - m) ^ C := by
  simp [weight]

theorem no_B_error_lower (m rA rB e ε : ℝ) (hm : 0 ≤ m) (he : |e - rA| ≤ ε) :
    m * |rB - rA| - ε ≤ |e - (m * rB + (1 - m) * rA)| := by
  have h1 : |(m * rB + (1 - m) * rA) - rA| = m * |rB - rA| := by
    rw [show (m * rB + (1 - m) * rA) - rA = m * (rB - rA) by ring, abs_mul, abs_of_nonneg hm]
  have h2 : |(m * rB + (1 - m) * rA) - rA| ≤ |e - (m * rB + (1 - m) * rA)| + |e - rA| := by
    calc |(m * rB + (1 - m) * rA) - rA| = |(e - rA) - (e - (m * rB + (1 - m) * rA))| := by ring_nf
      _ ≤ |e - rA| + |e - (m * rB + (1 - m) * rA)| := abs_sub _ _
      _ = |e - (m * rB + (1 - m) * rA)| + |e - rA| := add_comm _ _
  linarith

/-- Known-answer instance (T2 numbers rounded): m = .002, r_A = .024, r_B = .976, ε = .003 gives a lower bound
`.002 * .952 - .003 < 0`, i.e. the bound is vacuous there; for T1 cluster 1 (m = .0315, r_A = .39, r_B = .999, ε = .003)
it is positive (≈ .0162). -/
example : (0.0315 : ℝ) * |0.999 - 0.39| - 0.003 > 0.016 := by
  rw [abs_of_nonneg (by norm_num)]; norm_num

end WordEnergy.P41Critic

#print axioms WordEnergy.P41Critic.weight_total
#print axioms WordEnergy.P41Critic.marginal_mean
#print axioms WordEnergy.P41Critic.estimate_unbiased
#print axioms WordEnergy.P41Critic.prob_no_B
#print axioms WordEnergy.P41Critic.no_B_error_lower
