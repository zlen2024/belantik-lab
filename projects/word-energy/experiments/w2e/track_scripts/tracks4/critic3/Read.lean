import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.Complex.Trigonometric
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
open Real
/-- One read group with s,t fixed: a has field A, b has field -A, both coupled with strength J to s and t.
Expected read = P(b=1) - P(a=1) = (tanh(J(s+t)-A) - tanh(J(s+t)+A))/2. -/
noncomputable def readG (J A s t : ℝ) : ℝ := (tanh (J*(s+t)-A) - tanh (J*(s+t)+A))/2

lemma sinh_pos' {x : ℝ} (h : 0 < x) : 0 < sinh x := by
  rw [sinh_eq]; have := exp_lt_exp.mpr (show -x < x by linarith); linarith

lemma cosh_gt' {y : ℝ} (h : y ≠ 0) : 1 < cosh (2*y) := by
  have hs : sinh y ≠ 0 := by
    intro h0; rw [sinh_eq] at h0
    have : exp y = exp (-y) := by linarith
    have := exp_injective this; exact h (by linarith)
  have := cosh_two_mul y; have := cosh_sq y; have := pow_pos (abs_pos.mpr hs) 2
  rw [sq_abs] at this; linarith

lemma readG_eq (A x : ℝ) : tanh (x-A) - tanh (x+A) = -(2 * sinh (2*A) / (cosh (2*x) + cosh (2*A))) := by
  have h1 := cosh_pos (x-A); have h2 := cosh_pos (x+A)
  have hs : sinh (x-A) * cosh (x+A) - cosh (x-A) * sinh (x+A) = - sinh (2*A) := by
    rw [← sinh_sub, ← sinh_neg]; congr 1; ring
  have hc : cosh (2*x) + cosh (2*A) = 2 * (cosh (x-A) * cosh (x+A)) := by
    have e : ∀ p q : ℝ, cosh (p+q) + cosh (q-p) = 2 * (cosh p * cosh q) := by
      intro p q; rw [cosh_add, cosh_sub]; ring
    have := e (x-A) (x+A)
    rwa [show x-A+(x+A) = 2*x by ring, show x+A-(x-A) = 2*A by ring] at this
  rw [tanh_eq_sinh_div_cosh, tanh_eq_sinh_div_cosh, hc, div_sub_div _ _ h1.ne' h2.ne', hs]
  field_simp

/-- J ≠ 0, A > 0: the expected read is strictly larger when the two spins agree than when they disagree. -/
theorem read_agree_gt_disagree (J A : ℝ) (hJ : J ≠ 0) (hA : 0 < A) (s u : ℝ)
    (hs : s = 1 ∨ s = -1) : readG J A u (-u) < readG J A s s := by
  unfold readG
  rw [readG_eq, readG_eq]
  have hsA : 0 < sinh (2*A) := sinh_pos' (by linarith)
  have hcA := cosh_pos (2*A)
  have h0 : cosh (2*(J*(u + -u))) = 1 := by simp
  have hgt : 1 < cosh (2*(J*(s+s))) := by
    apply cosh_gt'; apply mul_ne_zero hJ; rcases hs with h | h <;> rw [h] <;> norm_num
  rw [h0]
  have := div_lt_div_of_pos_left (show 0 < 2 * sinh (2*A) by linarith)
    (show 0 < 1 + cosh (2*A) by linarith)
    (show 1 + cosh (2*A) < cosh (2*(J*(s+s))) + cosh (2*A) by linarith)
  linarith
/-- Zero coupling: the read cannot see s and t at all. -/
theorem read_zero (A s t u v : ℝ) : readG 0 A s t = readG 0 A u v := by simp [readG]
#print axioms read_agree_gt_disagree
#print axioms read_zero
