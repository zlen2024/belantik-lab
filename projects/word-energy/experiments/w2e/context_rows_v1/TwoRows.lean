import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.Complex.Trigonometric
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Algebra.Order.BigOperators.GroupWithZero.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity

namespace WordEnergy.TwoRows
open scoped BigOperators

def sp (b : Bool) : ℝ := if b then 1 else -1

noncomputable def R {c : ℕ} (J : ℝ) (h x : Fin c → ℝ) : ℝ :=
  ∏ i, (1 + Real.tanh J * Real.tanh (h i) * x i)

noncomputable def Z {V : Type*} [Fintype V] [DecidableEq V]
    (E : Finset (V × V)) (K : ℝ) (u : V → ℝ) : ℝ :=
  ∑ y : V → Bool, Real.exp ((∑ b, if y b then u b else 0) + K * ∑ e ∈ E, sp (y e.1) * sp (y e.2))

variable {V : Type*} [Fintype V] [DecidableEq V] {c : ℕ}

/-- exp of the row evidence, up to the constant Z(f). -/
noncomputable def W (E : Finset (V × V)) (J K f : ℝ) (h t : V → Fin c → ℝ) : ℝ :=
  Z E K fun b => f + Real.log (R J (h b) (t b))

/-- E_{w|c}(t) for two rows; the context enters only through p1, p2. -/
noncomputable def energy (E : Finset (V × V)) (J K f p1 p2 : ℝ) (h1 h2 t : V → Fin c → ℝ) : ℝ :=
  -Real.log (p1 * (W E J K f h1 t / Z E K fun _ => f) + p2 * (W E J K f h2 t / Z E K fun _ => f))

/-- flip spin i of wheel b -/
def flip (t : V → Fin c → ℝ) (b : V) (i : Fin c) : V → Fin c → ℝ :=
  Function.update t b (Function.update (t b) i (-(t b i)))

theorem Z_pos (E : Finset (V × V)) (K : ℝ) (u : V → ℝ) : 0 < Z E K u :=
  Finset.sum_pos (fun _ _ => Real.exp_pos _) Finset.univ_nonempty

theorem Z_lt (E : Finset (V × V)) (K : ℝ) (u v : V → ℝ) (h : ∀ b, u b ≤ v b) (b : V)
    (hb : u b < v b) : Z E K u < Z E K v := by
  unfold Z
  apply Finset.sum_lt_sum
  · intro y _
    apply Real.exp_le_exp.2
    have : (∑ b, if y b then u b else 0) ≤ ∑ b, if y b then v b else 0 :=
      Finset.sum_le_sum fun a _ => by split_ifs <;> [exact h a; exact le_rfl]
    linarith
  · refine ⟨fun _ => true, Finset.mem_univ _, Real.exp_lt_exp.2 ?_⟩
    have : (∑ a, u a) < ∑ a, v a := Finset.sum_lt_sum (fun a _ => h a) ⟨b, Finset.mem_univ _, hb⟩
    simpa using this

theorem fac_pos (J h x : ℝ) (hx : x = 1 ∨ x = -1) : 0 < 1 + Real.tanh J * Real.tanh h * x := by
  have a : |Real.tanh J * Real.tanh h| < 1 := by
    rw [abs_mul]
    exact mul_lt_one_of_nonneg_of_lt_one_left (abs_nonneg _) (Real.abs_tanh_lt_one J)
      (Real.abs_tanh_lt_one h).le
  obtain ⟨l, r⟩ := abs_lt.1 a
  rcases hx with e | e <;> rw [e] <;> linarith

theorem tanh_pos' {x : ℝ} (h : 0 < x) : 0 < Real.tanh x := by
  rw [Real.tanh_eq_sinh_div_cosh]; refine div_pos ?_ (Real.cosh_pos x); rw [Real.sinh_eq]; have := Real.exp_lt_exp.2 (show -x < x by linarith); linarith

theorem gain (J h x : ℝ) (hJ : 0 < J) (hh : h * x < 0) (hx : x = 1 ∨ x = -1) :
    Real.tanh J * Real.tanh h * x < Real.tanh J * Real.tanh h * -x := by
  have j := tanh_pos' hJ
  rcases hx with e | e <;> subst e
  · have : 0 < Real.tanh (-h) := tanh_pos' (by linarith)
    rw [Real.tanh_neg] at this
    nlinarith [mul_pos j this]
  · have : 0 < Real.tanh h := tanh_pos' (by linarith)
    nlinarith [mul_pos j this]

/-- Turning one spin towards the sign of its field strictly raises that row's evidence,
for every hub graph, every K and every f. -/
theorem W_flip (E : Finset (V × V)) (J K f : ℝ) (hJ : 0 < J) (h t : V → Fin c → ℝ)
    (ht : ∀ b i, t b i = 1 ∨ t b i = -1) (b : V) (i : Fin c) (hi : h b i * t b i < 0) :
    W E J K f h t < W E J K f h (flip t b i) := by
  have key : R J (h b) (t b) < R J (h b) (flip t b i b) := by
    unfold R
    apply Finset.prod_lt_prod₀
    · intro j _; exact fac_pos J _ _ (ht b j)
    · intro j _
      by_cases e : j = i
      · subst e; simp only [flip, Function.update_self]; linarith [gain J _ _ hJ hi (ht b j)]
      · simp [flip, Function.update_of_ne e]
    · refine ⟨i, Finset.mem_univ _, ?_⟩
      simp only [flip, Function.update_self]; linarith [gain J _ _ hJ hi (ht b i)]
  have pos : 0 < R J (h b) (t b) := Finset.prod_pos fun j _ => fac_pos J _ _ (ht b j)
  apply Z_lt E K _ _ _ b
  · have := Real.log_lt_log pos key; linarith
  · intro a
    by_cases e : a = b
    · subst e; have := Real.log_lt_log pos key; linarith
    · simp [flip, Function.update_of_ne e]

/-- Main statement. For EVERY context (every p1, p2 > 0): in a valley (no single flip lowers the
energy), each spin on which the two rows agree in sign has that common sign. -/
theorem valley_agrees (E : Finset (V × V)) (J K f p1 p2 : ℝ) (hJ : 0 < J) (h1' : 0 < p1) (h2' : 0 < p2)
    (h1 h2 t : V → Fin c → ℝ) (ht : ∀ b i, t b i = 1 ∨ t b i = -1)
    (valley : ∀ b i, energy E J K f p1 p2 h1 h2 t ≤ energy E J K f p1 p2 h1 h2 (flip t b i))
    (b : V) (i : Fin c) (same : 0 < h1 b i * h2 b i) : 0 < h1 b i * t b i := by
  by_contra q
  have ne1 : h1 b i ≠ 0 := fun z => by simp [z] at same
  have tn : t b i ≠ 0 := by rcases ht b i with e | e <;> rw [e] <;> norm_num
  have a1 : h1 b i * t b i < 0 := lt_of_le_of_ne (not_lt.1 q) (mul_ne_zero ne1 tn)
  have a2 : h2 b i * t b i < 0 := by
    rcases ht b i with e | e <;> rw [e] at a1 ⊢ <;> nlinarith
  have g1 := W_flip E J K f hJ h1 t ht b i a1
  have g2 := W_flip E J K f hJ h2 t ht b i a2
  have z := Z_pos E K fun _ : V => f
  have w1 : 0 < W E J K f h1 t := Z_pos _ _ _
  have w2 : 0 < W E J K f h2 t := Z_pos _ _ _
  have s1 := mul_lt_mul_of_pos_left (div_lt_div_of_pos_right g1 z) h1'
  have s2 := mul_lt_mul_of_pos_left (div_lt_div_of_pos_right g2 z) h2'
  have l := Real.log_lt_log (by positivity) (add_lt_add s1 s2)
  have v := valley b i
  unfold energy at v
  linarith

/-- Corollary. If the two rows have the same sign pattern there is at most one valley, and it is the
same one for every context. -/
theorem one_valley (E : Finset (V × V)) (J K f p1 p2 q1 q2 : ℝ) (hJ : 0 < J) (a1 : 0 < p1)
    (a2 : 0 < p2) (a3 : 0 < q1) (a4 : 0 < q2) (h1 h2 t t' : V → Fin c → ℝ)
    (ht : ∀ b i, t b i = 1 ∨ t b i = -1) (ht' : ∀ b i, t' b i = 1 ∨ t' b i = -1)
    (same : ∀ b i, 0 < h1 b i * h2 b i)
    (v : ∀ b i, energy E J K f p1 p2 h1 h2 t ≤ energy E J K f p1 p2 h1 h2 (flip t b i))
    (v' : ∀ b i, energy E J K f q1 q2 h1 h2 t' ≤ energy E J K f q1 q2 h1 h2 (flip t' b i)) :
    t = t' := by
  funext b i
  have x := valley_agrees E J K f p1 p2 hJ a1 a2 h1 h2 t ht v b i (same b i)
  have y := valley_agrees E J K f q1 q2 hJ a3 a4 h1 h2 t' ht' v' b i (same b i)
  rcases ht b i with e | e <;> rcases ht' b i with e' | e' <;> rw [e] at x ⊢ <;> rw [e'] at y ⊢ <;> linarith

end WordEnergy.TwoRows
#print axioms WordEnergy.TwoRows.valley_agrees
#print axioms WordEnergy.TwoRows.one_valley
