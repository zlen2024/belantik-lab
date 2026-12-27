import Mathlib.Analysis.Complex.Trigonometric
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity


/-! Readout identity of experiments/w2e/spin_read_v1/readout.py for ONE group of five spins s,t,a,b,c.
Weight exp(h s + g t + A a - A b + J (s+t)(a+b) + e (s-t) c), all spins in {-1,+1}.
Hypothesis `he` is the definition of EC (cosh (2e) = cosh(2J+A) cosh(2J-A) / cosh(A)^2).
Score = [b=+1] - [a=+1] = (b-a)/2. Real-number statement only: nothing about sampling, training or hardware. -/

open Real

noncomputable def wt (h g A J e s t a b c : ℝ) : ℝ :=
  exp (h*s + g*t + A*a - A*b + J*(s+t)*(a+b) + e*(s-t)*c)

/-- sum over the two spin values -/
def S2 (f : ℝ → ℝ) : ℝ := f 1 + f (-1)

theorem inner_norm (h g A J e s t : ℝ) :
    S2 (fun a => S2 fun b => S2 fun c => wt h g A J e s t a b c) =
      exp (h*s + g*t) * (2*cosh (J*(s+t)+A)) * (2*cosh (J*(s+t)-A)) * (2*cosh (e*(s-t))) := by
  simp only [S2, wt, cosh_eq]
  ring_nf
  simp only [← exp_add]
  ring_nf

theorem inner_score (h g A J e s t : ℝ) :
    S2 (fun a => S2 fun b => S2 fun c => wt h g A J e s t a b c * ((b - a)/2)) =
      - exp (h*s + g*t) * (2 * sinh (2*A)) * (2*cosh (e*(s-t))) := by
  simp only [S2, wt, cosh_eq, sinh_eq]
  ring_nf
  simp only [← exp_add]
  ring_nf

theorem readout_identity (h g A J e : ℝ)
    (he : cosh (2*e) * cosh A ^ 2 = cosh (2*J+A) * cosh (2*J-A)) :
    S2 (fun s => S2 fun t => S2 fun a => S2 fun b => S2 fun c =>
        wt h g A J e s t a b c * ((b - a)/2)) =
      ( -(sinh (2*A)/4) * (1/(cosh (2*J+A) * cosh (2*J-A)) + 1/cosh A ^ 2)
        + (sinh (2*A)/4) * (1/cosh A ^ 2 - 1/(cosh (2*J+A) * cosh (2*J-A))) * (tanh h * tanh g) ) *
      S2 (fun s => S2 fun t => S2 fun a => S2 fun b => S2 fun c => wt h g A J e s t a b c) := by
  simp only [inner_norm, inner_score]
  simp only [S2]
  have r1 : J*(1+1)+A = 2*J+A := by ring
  have r2 : J*(1+1)-A = 2*J-A := by ring
  have r3 : J*(-1+-1)+A = -(2*J-A) := by ring
  have r4 : J*(-1+-1)-A = -(2*J+A) := by ring
  have r5 : J*(1+-1)+A = A := by ring
  have r6 : J*(1+-1)-A = -A := by ring
  have r7 : J*(-1+1)+A = A := by ring
  have r8 : J*(-1+1)-A = -A := by ring
  have r9 : e*(1-1) = 0 := by ring
  have r10 : e*(-1 - -1) = 0 := by ring
  have r11 : e*(1 - -1) = 2*e := by ring
  have r12 : e*(-1-1) = -(2*e) := by ring
  rw [r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12]
  simp only [cosh_neg, cosh_zero]
  have hP1 := cosh_pos (2*J+A)
  have hP2 := cosh_pos (2*J-A)
  have hA := cosh_pos A
  have hh := cosh_pos h
  have hg := cosh_pos g
  have hc : cosh (2*e) = cosh (2*J+A) * cosh (2*J-A) / cosh A ^ 2 := by
    field_simp; linarith
  have e1 : exp (h*1+g*1) = (cosh h + sinh h) * (cosh g + sinh g) := by
    rw [cosh_add_sinh, cosh_add_sinh, ← exp_add]; ring_nf
  have e2 : exp (h*1+g*(-1)) = (cosh h + sinh h) * (cosh g - sinh g) := by
    rw [cosh_add_sinh, cosh_sub_sinh, ← exp_add]; ring_nf
  have e3 : exp (h*(-1)+g*1) = (cosh h - sinh h) * (cosh g + sinh g) := by
    rw [cosh_sub_sinh, cosh_add_sinh, ← exp_add]; ring_nf
  have e4 : exp (h*(-1)+g*(-1)) = (cosh h - sinh h) * (cosh g - sinh g) := by
    rw [cosh_sub_sinh, cosh_sub_sinh, ← exp_add]; ring_nf
  rw [e1, e2, e3, e4, hc, tanh_eq_sinh_div_cosh, tanh_eq_sinh_div_cosh]
  field_simp
  ring

#print axioms readout_identity
