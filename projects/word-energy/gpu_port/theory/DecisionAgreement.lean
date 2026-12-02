import Mathlib.Analysis.SpecialFunctions.Log.Deriv

/-!
# GPU port: when do two backends make the same Metropolis decision?

Critic round 6 (Opus 5.5). The CPU reference and the candidate compute the same
log-ratio `δ` with different floating-point reduction orders (NumPy BLAS versus XLA),
so the two thresholds `exp (min 0 δ₁)` and `exp (min 0 δ₂)` may differ by a few ulp
even when every recorded output is bitwise equal. These lemmas state, on real numbers:

1. `decision_differs_iff`: the decisions `u < p` and `u < q` differ exactly when
   `u ∈ [min p q, max p q)`.
2. `interval_length`: that interval has length `|p - q|`, so for a uniform `u` on `[0,1]`
   and `p, q ∈ [0,1]` the probability of a different decision is `|p - q|` (the step from
   length to probability is the Lebesgue measure of an interval; it is not restated here
   because the pinned Mathlib build has no `MeasureTheory` object files).
3. `abs_exp_min_sub_le`: `x ↦ exp (min 0 x)` is 1-Lipschitz, so the threshold gap is at
   most the gap `|δ₁ - δ₂|` of the log-ratios.
4. `metropolis_decision_differs`: combining 1-3, every `u` giving a different Metropolis
   decision lies in an interval `[a, a + ℓ)` with `ℓ ≤ |δ₁ - δ₂|`.

NOT proved: the size of the actual floating-point gaps on any backend, that NumPy's
`random()` (a lattice of multiples of `2^-53`) is a continuous uniform variable,
independence between comparisons, the Gibbs-step arithmetic, or anything about the
JAX/CUDA code. A union bound over `N` comparisons (any measure space) then gives a
divergence probability of at most `N * max gap`; that step is standard and not restated.
-/

namespace GpuPort

theorem decision_differs_iff (p q u : ℝ) :
    ¬((u < p) ↔ (u < q)) ↔ u ∈ Set.Ico (min p q) (max p q) := by
  rcases le_total p q with h | h
  · rw [min_eq_left h, max_eq_right h, Set.mem_Ico]
    constructor
    · intro hne
      by_cases hup : u < p
      · exact absurd ⟨fun _ => lt_of_lt_of_le hup h, fun _ => hup⟩ hne
      · by_cases huq : u < q
        · exact ⟨not_lt.mp hup, huq⟩
        · exact absurd ⟨fun hp => absurd hp hup, fun hq => absurd hq huq⟩ hne
    · rintro ⟨h1, h2⟩ hiff
      exact (not_lt.mpr h1) (hiff.mpr h2)
  · rw [min_eq_right h, max_eq_left h, Set.mem_Ico]
    constructor
    · intro hne
      by_cases huq : u < q
      · exact absurd ⟨fun _ => huq, fun _ => lt_of_lt_of_le huq h⟩ hne
      · by_cases hup : u < p
        · exact ⟨not_lt.mp huq, hup⟩
        · exact absurd ⟨fun hp => absurd hp hup, fun hq => absurd hq huq⟩ hne
    · rintro ⟨h1, h2⟩ hiff
      exact (not_lt.mpr h1) (hiff.mp h2)

theorem interval_length (p q : ℝ) : max p q - min p q = |p - q| := by
  rcases le_total p q with h | h
  · rw [max_eq_right h, min_eq_left h, abs_of_nonpos (by linarith)]
    ring
  · rw [max_eq_left h, min_eq_right h, abs_of_nonneg (by linarith)]

theorem abs_exp_sub_exp_le_of_nonpos {x y : ℝ} (hx : x ≤ 0) (hy : y ≤ 0) :
    |Real.exp x - Real.exp y| ≤ |x - y| := by
  wlog hxy : y ≤ x generalizing x y
  · rw [abs_sub_comm, abs_sub_comm x]
    exact this hy hx (le_of_lt (not_le.mp hxy))
  have h1 : Real.exp x - Real.exp y = Real.exp x * (1 - Real.exp (y - x)) := by
    rw [mul_sub, mul_one, ← Real.exp_add, show x + (y - x) = y by ring]
  have h2 : 0 ≤ 1 - Real.exp (y - x) := by
    have : Real.exp (y - x) ≤ 1 := Real.exp_le_one_iff.mpr (by linarith)
    linarith
  have h3 : 1 - Real.exp (y - x) ≤ x - y := by
    have := Real.add_one_le_exp (y - x)
    linarith
  have h4 : Real.exp x ≤ 1 := Real.exp_le_one_iff.mpr hx
  have h5 : 0 ≤ Real.exp x - Real.exp y := by
    rw [h1]
    exact mul_nonneg (Real.exp_pos x).le h2
  rw [abs_of_nonneg h5, abs_of_nonneg (by linarith), h1]
  calc Real.exp x * (1 - Real.exp (y - x)) ≤ 1 * (1 - Real.exp (y - x)) :=
        mul_le_mul_of_nonneg_right h4 h2
    _ ≤ x - y := by linarith

theorem abs_exp_min_sub_le (a b : ℝ) :
    |Real.exp (min 0 a) - Real.exp (min 0 b)| ≤ |a - b| := by
  refine (abs_exp_sub_exp_le_of_nonpos (min_le_left 0 a) (min_le_left 0 b)).trans ?_
  have h := abs_min_sub_min_le_max (0 : ℝ) a 0 b
  simp only [sub_self, abs_zero] at h
  exact h.trans (max_le (abs_nonneg _) le_rfl)

theorem metropolis_decision_differs (d₁ d₂ u : ℝ)
    (h : ¬((u < Real.exp (min 0 d₁)) ↔ (u < Real.exp (min 0 d₂)))) :
    ∃ a ℓ : ℝ, u ∈ Set.Ico a (a + ℓ) ∧ ℓ ≤ |d₁ - d₂| := by
  set p := Real.exp (min 0 d₁)
  set q := Real.exp (min 0 d₂)
  refine ⟨min p q, max p q - min p q, ?_, ?_⟩
  · rw [add_sub_cancel]
    exact (decision_differs_iff p q u).mp h
  · rw [interval_length]
    exact abs_exp_min_sub_le d₁ d₂

end GpuPort

#print axioms GpuPort.decision_differs_iff
#print axioms GpuPort.interval_length
#print axioms GpuPort.abs_exp_sub_exp_le_of_nonpos
#print axioms GpuPort.abs_exp_min_sub_le
#print axioms GpuPort.metropolis_decision_differs
