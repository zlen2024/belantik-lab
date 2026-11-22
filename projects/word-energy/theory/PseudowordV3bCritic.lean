import WordEnergy.Boltzmann

/-!
# Pseudoword V3b critic: finite claims about the frozen V2 control criterion (scratch)

V2 (frozen, validate_pseudoword_v3b.py): for each control group of n = 3 targets, the 95% percentile
CI of the target-bootstrap macro AUC must contain 1/2. A bootstrap resample is a map idx : Fin n → Fin n.

B1 (resample range). If every target value x i is strictly above c, then EVERY resample mean is strictly
   above c (symmetrically below). Hence every bootstrap quantile is > c and the percentile CI cannot
   contain c, however small the deviations are.
B2 (δ-closeness). If every |x i − c| ≤ δ, then every resample mean is within δ of c. So a V2 failure is
   compatible with all three control AUCs being within δ of 1/2.
B3 (sign counting). Of the 2³ = 8 above/below patterns of three values, exactly 2 are "all on one side";
   1 − (1 − 2/8)³ = 37/64. The probability step (i.i.d. continuous null symmetric about 1/2 makes each
   pattern equally likely) is NOT formalised.
-/

open Finset

namespace WordEnergy.PseudowordV3bCritic

/-- B1: a resample mean of values all strictly above `c` is strictly above `c`. -/
theorem resample_mean_gt {n : ℕ} (hn : 0 < n) (x : Fin n → ℝ) (idx : Fin n → Fin n) (c : ℝ)
    (h : ∀ i, c < x i) : c < (∑ i, x (idx i)) / n := by
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  rw [lt_div_iff₀ hn']
  have hlt : ∑ _i : Fin n, c < ∑ i, x (idx i) :=
    Finset.sum_lt_sum_of_nonempty ⟨⟨0, hn⟩, Finset.mem_univ _⟩ (fun i _ => h (idx i))
  simpa [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_comm] using hlt

/-- B1, symmetric form (all below). -/
theorem resample_mean_lt {n : ℕ} (hn : 0 < n) (x : Fin n → ℝ) (idx : Fin n → Fin n) (c : ℝ)
    (h : ∀ i, x i < c) : (∑ i, x (idx i)) / n < c := by
  have h' := resample_mean_gt hn (fun i => -x i) idx (-c) (fun i => by linarith [h i])
  have e : (∑ i, (fun i => -x i) (idx i)) / (n : ℝ) = -((∑ i, x (idx i)) / n) := by
    simp [Finset.sum_neg_distrib, neg_div]
  rw [e] at h'; linarith

/-- B2: δ-closeness of every value implies δ-closeness of every resample mean. -/
theorem resample_mean_close {n : ℕ} (hn : 0 < n) (x : Fin n → ℝ) (idx : Fin n → Fin n) (c δ : ℝ)
    (h : ∀ i, |x i - c| ≤ δ) : |(∑ i, x (idx i)) / n - c| ≤ δ := by
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have e : (∑ i, x (idx i)) / n - c = (∑ i, (x (idx i) - c)) / n := by
    rw [Finset.sum_sub_distrib]
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp
  rw [e, abs_div, abs_of_pos hn', div_le_iff₀ hn']
  calc |∑ i, (x (idx i) - c)| ≤ ∑ i, |x (idx i) - c| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ _i : Fin n, δ := Finset.sum_le_sum (fun i _ => h (idx i))
    _ = δ * n := by simp [Finset.sum_const, Finset.card_univ, mul_comm]

/-- B3: exactly 2 of the 8 sign patterns of three values are constant. -/
theorem same_side_patterns :
    (Finset.univ.filter (fun s : Fin 3 → Bool => ∀ i j, s i = s j)).card = 2 := by decide

theorem total_patterns : Fintype.card (Fin 3 → Bool) = 8 := by decide

theorem any_of_three_groups : (1 : ℝ) - (1 - 2/8) ^ 3 = 37/64 := by norm_num

/-- Specification test on the measured p = .5 controls (.504, .501, .505): every resample mean > 1/2. -/
theorem measured_p05_every_resample_above (idx : Fin 3 → Fin 3) :
    (1/2 : ℝ) < (∑ i, (![0.504, 0.501, 0.505] : Fin 3 → ℝ) (idx i)) / 3 := by
  have := resample_mean_gt (by norm_num) (![0.504, 0.501, 0.505] : Fin 3 → ℝ) idx (1/2)
    (by intro i; fin_cases i <;> norm_num)
  simpa using this

/-- ... and every resample mean is within .005 of 1/2. -/
theorem measured_p05_every_resample_close (idx : Fin 3 → Fin 3) :
    |(∑ i, (![0.504, 0.501, 0.505] : Fin 3 → ℝ) (idx i)) / 3 - 1/2| ≤ 0.005 := by
  have := resample_mean_close (by norm_num) (![0.504, 0.501, 0.505] : Fin 3 → ℝ) idx (1/2) 0.005
    (by intro i; fin_cases i <;> norm_num [abs_le])
  simpa using this

end WordEnergy.PseudowordV3bCritic

#print axioms WordEnergy.PseudowordV3bCritic.resample_mean_gt
#print axioms WordEnergy.PseudowordV3bCritic.resample_mean_lt
#print axioms WordEnergy.PseudowordV3bCritic.resample_mean_close
#print axioms WordEnergy.PseudowordV3bCritic.same_side_patterns
#print axioms WordEnergy.PseudowordV3bCritic.total_patterns
#print axioms WordEnergy.PseudowordV3bCritic.any_of_three_groups
#print axioms WordEnergy.PseudowordV3bCritic.measured_p05_every_resample_above
#print axioms WordEnergy.PseudowordV3bCritic.measured_p05_every_resample_close
