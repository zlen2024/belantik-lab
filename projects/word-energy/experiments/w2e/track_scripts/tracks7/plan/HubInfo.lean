import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.FinCases

/-! Critic check for PLAN2: what one exact sample of the hub count says about shared evidence.
States `ω : Ω` (finite), base weight `w ω > 0` (chain couplings and hub fields are inside `w`),
`S ω` = number of hubs that are +1, `v` = evidence added equally to every hub:
P_v(ω) ∝ w ω * exp (v * S ω)   (rw.py: P(y) ∝ exp(sum_b u_b [y_b=+1] + K sum_b y_b y_{b+1}), u_b = v + f).
Exact finite sums only: nothing about THRML mixing, autocorrelation, unequal evidence, training or a chip. -/

open Finset

variable {Ω : Type*} [Fintype Ω]

noncomputable def Zv (w S : Ω → ℝ) (v : ℝ) : ℝ := ∑ ω, w ω * Real.exp (v * S ω)
noncomputable def Ev (w S f : Ω → ℝ) (v : ℝ) : ℝ := (∑ ω, w ω * Real.exp (v * S ω) * f ω) / Zv w S v
/-- variance of `S` under P_v -/
noncomputable def Vv (w S : Ω → ℝ) (v : ℝ) : ℝ := Ev w S (fun ω => (S ω - Ev w S S v) ^ 2) v

theorem Zv_pos [Nonempty Ω] (w S : Ω → ℝ) (hw : ∀ ω, 0 < w ω) (v : ℝ) : 0 < Zv w S v :=
  sum_pos (fun ω _ => mul_pos (hw ω) (Real.exp_pos _)) univ_nonempty

theorem Vv_eq [Nonempty Ω] (w S : Ω → ℝ) (hw : ∀ ω, 0 < w ω) (v : ℝ) :
    Vv w S v = Ev w S (fun ω => S ω ^ 2) v - Ev w S S v ^ 2 := by
  have hZ := (Zv_pos w S hw v).ne'
  have key : ∀ m : ℝ, ∑ ω, w ω * Real.exp (v * S ω) * (S ω - m) ^ 2 =
      (∑ ω, w ω * Real.exp (v * S ω) * S ω ^ 2) - 2 * m * (∑ ω, w ω * Real.exp (v * S ω) * S ω)
        + m ^ 2 * Zv w S v := by
    intro m
    unfold Zv
    rw [mul_sum, mul_sum, ← sum_sub_distrib, ← sum_add_distrib]
    exact sum_congr rfl fun ω _ => by ring
  unfold Vv
  have e : (∑ ω, w ω * Real.exp (v * S ω) * S ω) = Ev w S S v * Zv w S v := by
    unfold Ev; field_simp
  show (∑ ω, w ω * Real.exp (v * S ω) * (S ω - Ev w S S v) ^ 2) / Zv w S v = _
  rw [key, e]
  show _ = (∑ ω, w ω * Real.exp (v * S ω) * S ω ^ 2) / Zv w S v - _
  field_simp
  ring

/-- Response = fluctuation: the slope of the mean count in the shared evidence is its variance. -/
theorem response_eq_variance [Nonempty Ω] (w S : Ω → ℝ) (hw : ∀ ω, 0 < w ω) (v : ℝ) :
    HasDerivAt (Ev w S S) (Vv w S v) v := by
  have hZ := (Zv_pos w S hw v).ne'
  have hE : ∀ ω, HasDerivAt (fun v => Real.exp (v * S ω)) (Real.exp (v * S ω) * S ω) v := fun ω => by
    simpa using ((hasDerivAt_id v).mul_const (S ω)).exp
  have hZ' : HasDerivAt (Zv w S) (∑ ω, w ω * Real.exp (v * S ω) * S ω) v := by
    have h := HasDerivAt.fun_sum (u := univ) fun ω _ => (hE ω).const_mul (w ω)
    show HasDerivAt (fun v => ∑ ω, w ω * Real.exp (v * S ω)) _ v
    exact h.congr_deriv (sum_congr rfl fun ω _ => by ring)
  have hN : HasDerivAt (fun v => ∑ ω, w ω * Real.exp (v * S ω) * S ω)
      (∑ ω, w ω * Real.exp (v * S ω) * S ω ^ 2) v := by
    have h := HasDerivAt.fun_sum (u := univ) fun ω _ => ((hE ω).const_mul (w ω)).mul_const (S ω)
    refine h.congr_deriv (sum_congr rfl fun ω _ => by ring)
  have h := hN.div hZ' hZ
  refine h.congr_deriv ?_
  rw [Vv_eq w S hw v]
  unfold Ev
  field_simp

/-- Signal-to-noise of one exact sample: (slope of the mean)^2 / variance = variance.
So the chain beats uncoupled hubs per independent sample exactly by the ratio of Var S. -/
theorem info_eq_variance [Nonempty Ω] (w S : Ω → ℝ) (hw : ∀ ω, 0 < w ω) (v : ℝ)
    (hV : Vv w S v ≠ 0) : (deriv (Ev w S S) v) ^ 2 / Vv w S v = Vv w S v := by
  rw [(response_eq_variance w S hw v).deriv]; field_simp

/-- Non-vacuous: one free hub (w = 1) at v = 0 has variance 1/4. -/
theorem one_hub : Vv (fun _ : Fin 2 => (1 : ℝ)) (fun i => if i = 1 then 1 else 0) 0 = 1 / 4 := by
  simp [Vv, Ev, Zv, Fin.sum_univ_two]; norm_num

#print axioms response_eq_variance
#print axioms info_eq_variance
#print axioms one_hub
