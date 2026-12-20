import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Tactic.Ring
import Mathlib.Analysis.Complex.Trigonometric
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.LinearCombination

namespace WordEnergy.E1Direct

noncomputable def z (h : ℝ) : ℝ := Real.exp h + Real.exp (-h)
noncomputable def logZ (h : ℝ) : ℝ := Real.log (z h)
noncomputable def mean (h : ℝ) : ℝ := (Real.exp h - Real.exp (-h)) / z h
noncomputable def score (a b : ℝ) : ℝ := logZ ((a+b)/2) - (logZ a+logZ b)/2

/-- Derivative of the exact one-spin normalizer is its Boltzmann mean. -/
theorem logZ_deriv (h : ℝ) : HasDerivAt logZ (mean h) h := by
  have he : HasDerivAt (fun x : ℝ => Real.exp (-x)) (-Real.exp (-h)) h := by
    convert (Real.hasDerivAt_exp (-h)).comp h ((hasDerivAt_id h).neg) using 1
    · rfl
    · ring
  have hz : HasDerivAt z (Real.exp h - Real.exp (-h)) h := by
    convert (Real.hasDerivAt_exp h).add he using 1
    · rfl
  have hp : z h ≠ 0 := ne_of_gt (add_pos (Real.exp_pos _) (Real.exp_pos _))
  convert (Real.hasDerivAt_log hp).comp h hz using 1
  · rfl
  · unfold mean
    ring

/-- Exact gradient of joint log-BC with respect to the left field. -/
theorem score_left_deriv (a b : ℝ) :
    HasDerivAt (fun x => score x b) ((mean ((a+b)/2)-mean a)/2) a := by
  have hm : HasDerivAt (fun x : ℝ => (x+b)/2) (1/2 : ℝ) a := by
    simpa using ((hasDerivAt_id a).add_const b).div_const 2
  have hmid := (logZ_deriv ((a+b)/2)).comp a hm
  have hleft := ((logZ_deriv a).add_const (logZ b)).div_const 2
  convert hmid.sub hleft using 1
  · rfl
  · ring

end WordEnergy.E1Direct
#print axioms WordEnergy.E1Direct.logZ_deriv
#print axioms WordEnergy.E1Direct.score_left_deriv


namespace WordEnergy.E1Direct
open Real

theorem boltzmann_mean_tanh (h : ℝ) : mean h = tanh h := by
  rw [Real.tanh_eq_sinh_div_cosh, Real.sinh_eq, Real.cosh_eq]
  unfold mean z
  have hz : Real.exp h + Real.exp (-h) ≠ 0 := ne_of_gt (add_pos (Real.exp_pos _) (Real.exp_pos _))
  field_simp

theorem score_right_deriv (a b : ℝ) :
    HasDerivAt (fun y => score a y) ((tanh ((a+b)/2)-tanh b)/2) b := by
  have symm : (fun y => score a y) = (fun y => score y a) := by
    funext y
    unfold score
    rw [add_comm a y, add_comm (logZ a) (logZ y)]
  rw [symm, add_comm a b]
  simpa only [boltzmann_mean_tanh] using score_left_deriv b a

theorem stable_identity (a b : ℝ) :
    log (2 * cosh ((a+b)/2)) - (log (2 * cosh a) + log (2 * cosh b))/2 =
    -1/2 * log (1 + (sinh ((a-b)/2) / cosh ((a+b)/2))^2) := by
  let m := (a+b)/2
  let d := (a-b)/2
  have aux : cosh (m+d) * cosh (m-d) = cosh m ^ 2 + sinh d ^ 2 := by
    rw [cosh_add, cosh_sub]
    have hm := cosh_sq_sub_sinh_sq m
    have hd := cosh_sq_sub_sinh_sq d
    linear_combination (cosh m ^ 2) * hd + (sinh d ^ 2) * hm
  rw [show m+d=a by unfold m d; ring, show m-d=b by unfold m d; ring] at aux
  have hm := (cosh_pos m).ne'
  have ha := (cosh_pos a).ne'
  have hb := (cosh_pos b).ne'
  have ratio : 1 + (sinh d / cosh m)^2 = (cosh a * cosh b)/(cosh m)^2 := by
    rw [aux]
    field_simp
  change log (2 * cosh m) - (log (2 * cosh a) + log (2 * cosh b))/2 =
    -1/2 * log (1 + (sinh d / cosh m)^2)
  rw [ratio, log_div (mul_ne_zero ha hb) (pow_ne_zero _ hm), log_mul ha hb, log_pow,
    log_mul (by norm_num) ha, log_mul (by norm_num) hb, log_mul (by norm_num) hm]
  norm_num
  ring
end WordEnergy.E1Direct
#print axioms WordEnergy.E1Direct.boltzmann_mean_tanh
#print axioms WordEnergy.E1Direct.score_right_deriv
#print axioms WordEnergy.E1Direct.stable_identity
