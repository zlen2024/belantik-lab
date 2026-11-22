import WordEnergy.Boltzmann

/-!
# Sense gate R1 claims L1 and L2 (RESEARCH_SUPPORT_PLAN.md §7.3)

**L1 (objective audit).** For one context `x`, let `p : W → ℝ` be the true conditional
distribution of the center word, `p w = p(w | x) > 0`, and let the model put
`softmax (s) w = exp (s w) / Σ_v exp (s v)` on center `w`. The expected log-likelihood
`Σ_w p w * log (softmax s w)` is at most `Σ_w p w * log (p w)` (Gibbs), with equality only when
`softmax s = p`. Then every maximiser has `s w = log (p w) + log Z` for a context constant `Z`.
If the score is split as `s w = α * log (u w) + f w`, with `u` the marginal frequency and
`p w = exp (pmi w) * u w`, then `f w = pmi w + (1 - α) * log (u w) + log Z`. So the
context-dependent part of the score must carry `(1 - α) log u(w)` of word frequency.

This is the exact identity behind the predicted frequency slope `1 - α` (0.75 at α = 0.25; the
Du audit measured 0.68–0.76). It assumes a FREE score per (w, x). It says nothing about the
Ising6 parameter family, finite capacity, Adam, or data.

**L2 (gate statistic).** For two senses with prevalence `p`, the probability that two random
windows share a sense is `p^2 + (1-p)^2 ≥ 1/2`. For any finite family of pair distances: if
strictly more than half are `≤ ε`, every median is `≤ ε`. Hence the median between-window TV of
G2 is controlled by within-sense pairs whenever same-sense pairs are a strict majority.
The probabilistic step (sampled pair fractions) is NOT formalised here.
-/

open Finset Real

namespace WordEnergy.SenseGateObjective

section L1

variable {W : Type*} [Fintype W]

/-- Softmax over a finite candidate set. -/
noncomputable def softmax (s : W → ℝ) (w : W) : ℝ := exp (s w) / ∑ v, exp (s v)

lemma sum_exp_pos [Nonempty W] (s : W → ℝ) : 0 < ∑ v, exp (s v) :=
  Finset.sum_pos (fun v _ => exp_pos (s v)) Finset.univ_nonempty

lemma softmax_pos [Nonempty W] (s : W → ℝ) (w : W) : 0 < softmax s w :=
  div_pos (exp_pos _) (sum_exp_pos s)

lemma softmax_sum [Nonempty W] (s : W → ℝ) : ∑ w, softmax s w = 1 := by
  unfold softmax
  simp_rw [div_eq_mul_inv]
  rw [← Finset.sum_mul]
  exact mul_inv_cancel₀ (sum_exp_pos s).ne'

/-- Termwise Gibbs bound (also valid when `p = 0`). -/
lemma gibbs_term {p q : ℝ} (hp : 0 ≤ p) (hq : 0 < q) :
    p * log q ≤ p * log p + (q - p) := by
  rcases hp.eq_or_lt with h | h
  · subst h; simp; linarith
  · have h1 := log_le_sub_one_of_pos (div_pos hq h)
    rw [log_div hq.ne' h.ne'] at h1
    have h2 : p * (log q - log p) ≤ p * (q / p - 1) := mul_le_mul_of_nonneg_left h1 h.le
    have h3 : p * (q / p - 1) = q - p := by field_simp
    nlinarith [h2, h3]

lemma gibbs_term_strict {p q : ℝ} (hp : 0 < p) (hq : 0 < q) (hne : q ≠ p) :
    p * log q < p * log p + (q - p) := by
  have hr : q / p ≠ 1 := by
    intro h; apply hne; field_simp at h; linarith
  have h1 := log_lt_sub_one_of_pos (div_pos hq hp) hr
  rw [log_div hq.ne' hp.ne'] at h1
  have h2 : p * (log q - log p) < p * (q / p - 1) := mul_lt_mul_of_pos_left h1 hp
  have h3 : p * (q / p - 1) = q - p := by field_simp
  nlinarith [h2, h3]

/-- **L1a (Gibbs).** Cross-entropy of any positive normalised `q` is at least the entropy of `p`. -/
theorem gibbs (p q : W → ℝ) (hp : ∀ w, 0 ≤ p w) (hq : ∀ w, 0 < q w)
    (hp1 : ∑ w, p w = 1) (hq1 : ∑ w, q w = 1) :
    ∑ w, p w * log (q w) ≤ ∑ w, p w * log (p w) := by
  have h := Finset.sum_le_sum (fun w (_ : w ∈ (univ : Finset W)) => gibbs_term (hp w) (hq w))
  rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, hp1, hq1] at h
  linarith

/-- **L1b (strict Gibbs).** If `q` differs from `p` at a point of positive `p`-mass, the bound is strict. -/
theorem gibbs_strict (p q : W → ℝ) (hp : ∀ w, 0 ≤ p w) (hq : ∀ w, 0 < q w)
    (hp1 : ∑ w, p w = 1) (hq1 : ∑ w, q w = 1) (hne : ∃ w, 0 < p w ∧ q w ≠ p w) :
    ∑ w, p w * log (q w) < ∑ w, p w * log (p w) := by
  obtain ⟨w0, hw0, hne0⟩ := hne
  have h := Finset.sum_lt_sum (fun w (_ : w ∈ (univ : Finset W)) => gibbs_term (hp w) (hq w))
    ⟨w0, mem_univ _, gibbs_term_strict hw0 (hq w0) hne0⟩
  rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, hp1, hq1] at h
  linarith

/-- **L1c.** A softmax that attains the entropy bound reproduces `p` exactly, so the score is
`log p + log Z` (requires full support `p > 0`). -/
theorem optimal_score_form [Nonempty W] (s p : W → ℝ) (hp : ∀ w, 0 < p w) (hp1 : ∑ w, p w = 1)
    (hopt : ∑ w, p w * log (p w) ≤ ∑ w, p w * log (softmax s w)) :
    ∀ w, s w = log (p w) + log (∑ v, exp (s v)) := by
  have heq : ∀ w, softmax s w = p w := by
    by_contra hcon
    push_neg at hcon
    obtain ⟨w0, hw0⟩ := hcon
    have := gibbs_strict p (softmax s) (fun w => (hp w).le) (softmax_pos s) hp1 (softmax_sum s)
      ⟨w0, hp w0, hw0⟩
    linarith
  intro w
  have hZ := sum_exp_pos s
  have h := heq w
  unfold softmax at h
  rw [← h, log_div (exp_pos _).ne' hZ.ne', log_exp]
  ring

/-- Conversely `s = log p + b` attains the bound: its softmax is `p`. -/
theorem softmax_log_add [Nonempty W] (p : W → ℝ) (hp : ∀ w, 0 < p w) (hp1 : ∑ w, p w = 1) (b : ℝ) :
    softmax (fun w => log (p w) + b) = p := by
  funext w
  unfold softmax
  have hsum : ∑ v, exp (log (p v) + b) = exp b := by
    simp_rw [exp_add, exp_log (hp _)]
    rw [← Finset.sum_mul, hp1, one_mul]
  rw [hsum, exp_add, exp_log (hp w)]
  field_simp

omit [Fintype W] in
/-- **L1d (frequency share).** With `p w = exp (pmi w) * u w` and score `α log u + f`, an optimal
score `s w = log (p w) + c` forces `f w = pmi w + (1 - α) log (u w) + c`. -/
theorem frequency_share (u pmi f : W → ℝ) (α c : ℝ) (hu : ∀ w, 0 < u w)
    (hs : ∀ w, α * log (u w) + f w = log (exp (pmi w) * u w) + c) :
    ∀ w, f w = pmi w + (1 - α) * log (u w) + c := by
  intro w
  have h := hs w
  rw [log_mul (exp_pos _).ne' (hu w).ne', log_exp] at h
  linarith

end L1

section L2

/-- **L2a.** Two senses: same-sense pair probability is at least one half. -/
theorem two_sense_same_ge_half (p : ℝ) : 1 / 2 ≤ p ^ 2 + (1 - p) ^ 2 := by
  nlinarith [sq_nonneg (2 * p - 1)]

/-- Equality only at the balanced split. -/
theorem two_sense_same_eq_half_iff (p : ℝ) : p ^ 2 + (1 - p) ^ 2 = 1 / 2 ↔ p = 1 / 2 := by
  constructor
  · intro h
    have : (2 * p - 1) ^ 2 = 0 := by nlinarith
    have := pow_eq_zero_iff (n := 2) (by norm_num) |>.mp this
    linarith
  · intro h; subst h; norm_num

/-- **L2b (median bound).** If strictly more than half of the finite family `x` is `≤ ε`, any
`m` with at least half the family `≥ m` (an upper half-point, which every median satisfies)
is `≤ ε`. -/
theorem median_le_of_majority {I : Type*} [Fintype I] (x : I → ℝ) (ε m : ℝ)
    (hmaj : Fintype.card I < 2 * (univ.filter (fun i => x i ≤ ε)).card)
    (hmed : Fintype.card I ≤ 2 * (univ.filter (fun i => m ≤ x i)).card) : m ≤ ε := by
  by_contra h
  push_neg at h
  have hsub : univ.filter (fun i => m ≤ x i) ⊆ univ.filter (fun i => ¬ x i ≤ ε) := by
    intro i hi
    simp only [mem_filter, mem_univ, true_and] at hi ⊢
    intro h'; linarith
  have hc := card_le_card hsub
  have hsum := Finset.card_filter_add_card_filter_not (s := (univ : Finset I)) (fun i => x i ≤ ε)
  rw [card_univ] at hsum
  omega

end L2

end WordEnergy.SenseGateObjective
