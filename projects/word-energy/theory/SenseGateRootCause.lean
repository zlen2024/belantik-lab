import WordEnergy.Boltzmann

/-!
# Sense gate Du root cause: when is a point-mass center code optimal?

Finite state type `ι` (e.g. the 64 states of six spins), finite window type `J`
(windows of one target word, repeated windows allowed as distinct indices).
`M j s > 0` is the product of cue messages of window `j` at center state `s`
(`M j s = exp (f_j s)` with `f_j = Σ_c log m_c`). For a center code `q` in the simplex the
window likelihood numerator is `Σ_s q s * M j s`, and

  `F q = Σ_j log (Σ_s q s * M j s)`.

`F` is the positive-window (numerator) part of the target's log-likelihood with all other
parameters frozen. The softmax denominator of objective O1 is NOT part of `F`.
-/

open Finset Real

namespace WordEnergy.SenseGateRootCause

variable {ι J : Type*} [Fintype ι] [DecidableEq ι] [Fintype J]

/-- Numerator objective of one target. -/
noncomputable def F (M : J → ι → ℝ) (q : ι → ℝ) : ℝ := ∑ j, log (∑ s, q s * M j s)

lemma mix_pos (M : J → ι → ℝ) (q : ι → ℝ) (hM : ∀ j s, 0 < M j s) (hq : ∀ s, 0 ≤ q s)
    (hq1 : ∑ s, q s = 1) (j : J) : 0 < ∑ s, q s * M j s := by
  obtain ⟨s, hs⟩ : ∃ s, 0 < q s := by
    by_contra h; push_neg at h
    have : ∑ s, q s ≤ 0 := sum_nonpos fun s _ => h s
    linarith
  exact lt_of_lt_of_le (mul_pos hs (hM j s))
    (single_le_sum (f := fun s => q s * M j s) (fun s _ => mul_nonneg (hq s) (hM j s).le) (mem_univ s))

/-- The point mass on `s0` has objective `Σ_j log (M j s0)`. -/
lemma F_pointmass (M : J → ι → ℝ) (s0 : ι) :
    F M (fun s => if s = s0 then 1 else 0) = ∑ j, log (M j s0) := by
  unfold F; simp

lemma log_le_log_add {x y : ℝ} (hx : 0 < x) (hy : 0 < y) : log x ≤ log y + (x / y - 1) := by
  have h := log_le_sub_one_of_pos (div_pos hx hy)
  rw [log_div hx.ne' hy.ne'] at h; linarith

/-- (A) Dominance: if `s0` maximises the message product in every window, the point mass on `s0`
is a global maximiser of `F` over the simplex. -/
theorem pointmass_optimal_of_dominant (M : J → ι → ℝ) (q : ι → ℝ) (s0 : ι)
    (hM : ∀ j s, 0 < M j s) (hq : ∀ s, 0 ≤ q s) (hq1 : ∑ s, q s = 1)
    (hdom : ∀ j s, M j s ≤ M j s0) : F M q ≤ ∑ j, log (M j s0) := by
  unfold F
  refine sum_le_sum fun j _ => log_le_log (mix_pos M q hM hq hq1 j) ?_
  calc ∑ s, q s * M j s ≤ ∑ s, q s * M j s0 :=
        sum_le_sum fun s _ => mul_le_mul_of_nonneg_left (hdom j s) (hq s)
    _ = M j s0 := by rw [← sum_mul, hq1, one_mul]

/-- (A') Strict dominance: under dominance, any code putting positive mass on a state `s1` that is
strictly worse than `s0` in some window is strictly worse than the point mass. -/
theorem pointmass_strict_of_dominant (M : J → ι → ℝ) (q : ι → ℝ) (s0 s1 : ι) (j0 : J)
    (hM : ∀ j s, 0 < M j s) (hq : ∀ s, 0 ≤ q s) (hq1 : ∑ s, q s = 1)
    (hdom : ∀ j s, M j s ≤ M j s0) (hpos : 0 < q s1) (hlt : M j0 s1 < M j0 s0) :
    F M q < ∑ j, log (M j s0) := by
  unfold F
  have hle : ∀ j, ∑ s, q s * M j s ≤ M j s0 := fun j => by
    calc ∑ s, q s * M j s ≤ ∑ s, q s * M j s0 :=
          sum_le_sum fun s _ => mul_le_mul_of_nonneg_left (hdom j s) (hq s)
      _ = M j s0 := by rw [← sum_mul, hq1, one_mul]
  refine sum_lt_sum (fun j _ => log_le_log (mix_pos M q hM hq hq1 j) (hle j))
    ⟨j0, mem_univ _, log_lt_log (mix_pos M q hM hq hq1 j0) ?_⟩
  calc ∑ s, q s * M j0 s < ∑ s, q s * M j0 s0 :=
        sum_lt_sum (fun s _ => mul_le_mul_of_nonneg_left (hdom j0 s) (hq s))
          ⟨s1, mem_univ _, mul_lt_mul_of_pos_left hlt hpos⟩
    _ = M j0 s0 := by rw [← sum_mul, hq1, one_mul]

/-- (A'') Converse-type corollary: a code that is at least as good as the point mass on `s0`
and keeps mass on a state `s1` ranked strictly below `s0` in some window requires a window
that ranks some state strictly above `s0` (crossing windows). -/
theorem crossing_needed (M : J → ι → ℝ) (q : ι → ℝ) (s0 s1 : ι) (j0 : J)
    (hM : ∀ j s, 0 < M j s) (hq : ∀ s, 0 ≤ q s) (hq1 : ∑ s, q s = 1)
    (hgood : ∑ j, log (M j s0) ≤ F M q) (hpos : 0 < q s1) (hlt : M j0 s1 < M j0 s0) :
    ∃ j s, M j s0 < M j s := by
  by_contra h; push_neg at h
  have := pointmass_strict_of_dominant M q s0 s1 j0 hM hq hq1 h hpos hlt
  linarith

/-- (B) Ratio criterion, sufficiency: if every state's window-averaged message ratio against `s0`
is at most one, the point mass on `s0` globally maximises the (concave) numerator objective. -/
theorem pointmass_optimal_of_ratio (M : J → ι → ℝ) (q : ι → ℝ) (s0 : ι)
    (hM : ∀ j s, 0 < M j s) (hq : ∀ s, 0 ≤ q s) (hq1 : ∑ s, q s = 1)
    (hrat : ∀ s, ∑ j, M j s / M j s0 ≤ (Fintype.card J : ℝ)) : F M q ≤ ∑ j, log (M j s0) := by
  unfold F
  have step : ∑ j, log (∑ s, q s * M j s) ≤
      ∑ j, (log (M j s0) + ((∑ s, q s * M j s) / M j s0 - 1)) :=
    sum_le_sum fun j _ => log_le_log_add (mix_pos M q hM hq hq1 j) (hM j s0)
  have swap : ∑ j, (∑ s, q s * M j s) / M j s0 = ∑ s, q s * ∑ j, M j s / M j s0 := by
    calc ∑ j, (∑ s, q s * M j s) / M j s0 = ∑ j, ∑ s, q s * (M j s / M j s0) :=
          sum_congr rfl fun j _ => by
            rw [div_eq_mul_inv, sum_mul]; exact sum_congr rfl fun s _ => by ring
      _ = ∑ s, ∑ j, q s * (M j s / M j s0) := sum_comm
      _ = ∑ s, q s * ∑ j, M j s / M j s0 := sum_congr rfl fun s _ => by rw [mul_sum]
  have bound : ∑ s, q s * ∑ j, M j s / M j s0 ≤ (Fintype.card J : ℝ) := by
    calc ∑ s, q s * ∑ j, M j s / M j s0 ≤ ∑ s, q s * (Fintype.card J : ℝ) :=
          sum_le_sum fun s _ => mul_le_mul_of_nonneg_left (hrat s) (hq s)
      _ = Fintype.card J := by rw [← sum_mul, hq1, one_mul]
  rw [sum_add_distrib, sum_sub_distrib, swap] at step
  simp only [sum_const, card_univ, nsmul_eq_mul, mul_one] at step
  linarith

lemma log_one_add_ge {x : ℝ} (hx : -1/2 ≤ x) : x - 2 * x ^ 2 ≤ log (1 + x) := by
  have hpos : 0 < 1 + x := by linarith
  have h := one_sub_inv_le_log_of_pos hpos
  have key : x - 2 * x ^ 2 ≤ 1 - (1 + x)⁻¹ := by
    rw [show 1 - (1 + x)⁻¹ = x / (1 + x) by field_simp; ring]
    rw [le_div_iff₀ hpos]
    nlinarith [sq_nonneg x]
  linarith

/-- (C) Ratio criterion, necessity: if some state `s1` has window-averaged ratio above one, a small
move of mass from `s0` to `s1` strictly increases the numerator objective. -/
theorem mixture_improves (M : J → ι → ℝ) (s0 s1 : ι) (hM : ∀ j s, 0 < M j s)
    (hA : (Fintype.card J : ℝ) < ∑ j, M j s1 / M j s0) :
    ∃ ε : ℝ, 0 < ε ∧ ε < 1 ∧
      ∑ j, log (M j s0) < ∑ j, log ((1 - ε) * M j s0 + ε * M j s1) := by
  set a : J → ℝ := fun j => M j s1 / M j s0 - 1 with ha_def
  have ha : ∀ j, -1 < a j := fun j => by
    have := div_pos (hM j s1) (hM j s0); simp only [ha_def]; linarith
  set A := ∑ j, a j
  set Q := ∑ j, a j ^ 2
  have hApos : 0 < A := by
    simp only [A, ha_def, sum_sub_distrib, sum_const, card_univ, nsmul_eq_mul, mul_one]; linarith
  have hQ : 0 ≤ Q := sum_nonneg fun j _ => sq_nonneg _
  set ε := min (1/2 : ℝ) (A / (4 * (Q + 1))) with hε
  have hεpos : 0 < ε := lt_min (by norm_num) (div_pos hApos (by linarith))
  have hεhalf : ε ≤ 1/2 := min_le_left _ _
  have hεA : ε * (4 * (Q + 1)) ≤ A := by
    have := min_le_right (1/2 : ℝ) (A / (4 * (Q + 1)))
    rwa [← hε, le_div_iff₀ (by linarith)] at this
  refine ⟨ε, hεpos, by linarith, ?_⟩
  have term : ∀ j, log (M j s0) + (ε * a j - 2 * (ε * a j) ^ 2) ≤
      log ((1 - ε) * M j s0 + ε * M j s1) := fun j => by
    have hx : -1/2 ≤ ε * a j := by nlinarith [ha j]
    have h1 : 0 < 1 + ε * a j := by linarith
    have heq : (1 - ε) * M j s0 + ε * M j s1 = M j s0 * (1 + ε * a j) := by
      have hne := (hM j s0).ne'
      have hd : M j s0 * (M j s1 / M j s0) = M j s1 := by field_simp
      simp only [ha_def]; linear_combination (-ε) * hd
    rw [heq, log_mul (hM j s0).ne' h1.ne']
    linarith [log_one_add_ge hx]
  have hsum := sum_le_sum fun j (_ : j ∈ univ) => term j
  have alg : ∑ j, (log (M j s0) + (ε * a j - 2 * (ε * a j) ^ 2)) =
      ∑ j, log (M j s0) + (ε * A - 2 * ε ^ 2 * Q) := by
    rw [sum_add_distrib, sum_sub_distrib]
    simp only [A, Q, mul_sum, mul_pow]
    congr 1; congr 1
    exact sum_congr rfl fun j _ => by ring
  rw [alg] at hsum
  have gain : 0 < ε * A - 2 * ε ^ 2 * Q := by nlinarith
  linarith

/-- (B+C) Exact characterisation for the numerator objective: the point mass on `s0` maximises `F`
over the simplex iff every state's window-averaged message ratio against `s0` is at most one. -/
theorem pointmass_global_max_iff (M : J → ι → ℝ) (s0 : ι) (hM : ∀ j s, 0 < M j s) :
    (∀ q : ι → ℝ, (∀ s, 0 ≤ q s) → ∑ s, q s = 1 → F M q ≤ ∑ j, log (M j s0)) ↔
      (∀ s, ∑ j, M j s / M j s0 ≤ (Fintype.card J : ℝ)) := by
  constructor
  · intro hopt s1
    by_contra hcon; push_neg at hcon
    obtain ⟨ε, h0, h1, hgt⟩ := mixture_improves M s0 s1 hM hcon
    let q : ι → ℝ := fun s => (1 - ε) * (if s = s0 then 1 else 0) + ε * (if s = s1 then 1 else 0)
    have hqn : ∀ s, 0 ≤ q s := fun s => by
      simp only [q]; split_ifs <;> nlinarith
    have hq1 : ∑ s, q s = 1 := by simp [q, sum_add_distrib]
    have hval : F M q = ∑ j, log ((1 - ε) * M j s0 + ε * M j s1) := by
      unfold F; congr 1; ext j; congr 1
      simp [q, add_mul, sum_add_distrib]
    have := hopt q hqn hq1
    linarith
  · intro hrat q hq hq1
    exact pointmass_optimal_of_ratio M q s0 hM hq hq1 hrat

end WordEnergy.SenseGateRootCause
