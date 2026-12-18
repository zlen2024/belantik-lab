import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset

/-!
Critic checks for Word2Energy (notes/OPUS_W2E_CRITIC.md). Real-number statements only; they do not
certify the JAX scorer, training, sampling or any data fit.

1. `w2e_score_bounded`: if every kernel entry lies in `[exp (-c), exp c]` and `p`, `q` are probability
   vectors, then `|log ∑ₛ ∑ₜ p s * q t * k s t| ≤ c`. Instantiation (paper, not formalised here):
   `k s t = exp (λ * ∑ᵢ sᵢ tᵢ)` on `{-1,1}^K` with `λ ≥ 0`, so `c = K * λ`; hence `|S_B| ≤ K λ` and every
   row of `g = γ S_B` spans at most `2 γ K λ` nats.
2. `w2e_softmax_heterophily`: for a symmetric score with `2 g(a,b) ≤ g(a,a) + g(b,b)` and any positive
   prior/normaliser, `p(b|a) p(a|b) ≤ p(a|a) p(b|b)` for `p(v|w) = f v * exp (g w v / T) / Z w`.
3. `w2e_tied_dot_cs`: the tied dot product `g(a,b) = ⟨u_a,u_b⟩` satisfies the same premise, so the
   heterophily restriction of (2) is shared by tied SGNS and by the B head.
-/

theorem w2e_score_bounded {ι : Type*} [Fintype ι] (p q : ι → ℝ) (k : ι → ι → ℝ) (c : ℝ)
    (hp0 : ∀ s, 0 ≤ p s) (hq0 : ∀ t, 0 ≤ q t) (hp1 : ∑ s, p s = 1) (hq1 : ∑ t, q t = 1)
    (hlo : ∀ s t, Real.exp (-c) ≤ k s t) (hhi : ∀ s t, k s t ≤ Real.exp c) :
    -c ≤ Real.log (∑ s, ∑ t, p s * q t * k s t) ∧
      Real.log (∑ s, ∑ t, p s * q t * k s t) ≤ c := by
  have hmass : ∑ s, ∑ t, p s * q t = 1 := by
    simp [← Finset.mul_sum, hq1, hp1]
  have hup : ∑ s, ∑ t, p s * q t * k s t ≤ Real.exp c := by
    calc ∑ s, ∑ t, p s * q t * k s t ≤ ∑ s, ∑ t, p s * q t * Real.exp c := by
          apply Finset.sum_le_sum; intro s _
          apply Finset.sum_le_sum; intro t _
          exact mul_le_mul_of_nonneg_left (hhi s t) (mul_nonneg (hp0 s) (hq0 t))
      _ = (∑ s, ∑ t, p s * q t) * Real.exp c := by
          rw [Finset.sum_mul]; congr 1; ext s; rw [Finset.sum_mul]
      _ = Real.exp c := by rw [hmass, one_mul]
  have hdown : Real.exp (-c) ≤ ∑ s, ∑ t, p s * q t * k s t := by
    calc Real.exp (-c) = (∑ s, ∑ t, p s * q t) * Real.exp (-c) := by rw [hmass, one_mul]
      _ = ∑ s, ∑ t, p s * q t * Real.exp (-c) := by
          rw [Finset.sum_mul]; congr 1; ext s; rw [Finset.sum_mul]
      _ ≤ ∑ s, ∑ t, p s * q t * k s t := by
          apply Finset.sum_le_sum; intro s _
          apply Finset.sum_le_sum; intro t _
          exact mul_le_mul_of_nonneg_left (hlo s t) (mul_nonneg (hp0 s) (hq0 t))
  have hpos : 0 < ∑ s, ∑ t, p s * q t * k s t := lt_of_lt_of_le (Real.exp_pos _) hdown
  constructor
  · have := Real.log_le_log (Real.exp_pos _) hdown
    rwa [Real.log_exp] at this
  · have := Real.log_le_log hpos hup
    rwa [Real.log_exp] at this

theorem w2e_softmax_heterophily {α : Type*} (f Z : α → ℝ) (g : α → α → ℝ) (T : ℝ) (a b : α)
    (hT : 0 < T) (hfa : 0 < f a) (hfb : 0 < f b) (hZa : 0 < Z a) (hZb : 0 < Z b)
    (hsym : g a b = g b a) (hcs : 2 * g a b ≤ g a a + g b b) :
    (f b * Real.exp (g a b / T) / Z a) * (f a * Real.exp (g b a / T) / Z b) ≤
      (f a * Real.exp (g a a / T) / Z a) * (f b * Real.exp (g b b / T) / Z b) := by
  have e1 : Real.exp (g a b / T) * Real.exp (g b a / T) ≤
      Real.exp (g a a / T) * Real.exp (g b b / T) := by
    rw [← Real.exp_add, ← Real.exp_add, Real.exp_le_exp, ← hsym, ← add_div, ← add_div]
    exact div_le_div_of_nonneg_right (by linarith) hT.le
  have hc : 0 ≤ f a * f b / (Z a * Z b) := by positivity
  calc (f b * Real.exp (g a b / T) / Z a) * (f a * Real.exp (g b a / T) / Z b)
        = f a * f b / (Z a * Z b) * (Real.exp (g a b / T) * Real.exp (g b a / T)) := by
          field_simp
    _ ≤ f a * f b / (Z a * Z b) * (Real.exp (g a a / T) * Real.exp (g b b / T)) :=
          mul_le_mul_of_nonneg_left e1 hc
    _ = (f a * Real.exp (g a a / T) / Z a) * (f b * Real.exp (g b b / T) / Z b) := by
          field_simp

theorem w2e_tied_dot_cs {n : ℕ} (u v : Fin n → ℝ) :
    2 * ∑ i, u i * v i ≤ ∑ i, u i * u i + ∑ i, v i * v i := by
  have h : ∀ i ∈ Finset.univ, 2 * (u i * v i) ≤ u i * u i + v i * v i := by
    intro i _; nlinarith [sq_nonneg (u i - v i)]
  have := Finset.sum_le_sum h
  rw [← Finset.mul_sum, Finset.sum_add_distrib] at this
  exact this

#print axioms w2e_score_bounded
#print axioms w2e_softmax_heterophily
#print axioms w2e_tied_dot_cs
