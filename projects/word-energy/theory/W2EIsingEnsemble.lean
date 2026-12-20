import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

namespace WordEnergy.IsingEnsemble

noncomputable def field (t : ℝ) : ℝ := Real.log (Real.cos t / Real.sin t)
noncomputable def positive (h : ℝ) : ℝ := Real.exp h / (Real.exp h + Real.exp (-h))

/-- The normalized Boltzmann mass of +1 is cos²(t). -/
theorem spin_probability (t : ℝ) (hc : 0 < Real.cos t) (hs : 0 < Real.sin t) :
    positive (field t) = Real.cos t ^ 2 := by
  unfold positive field
  rw [Real.exp_neg, Real.exp_log (div_pos hc hs)]
  have hn : Real.cos t ^ 2 + Real.sin t ^ 2 = 1 := Real.cos_sq_add_sin_sq t
  field_simp [hc.ne', hs.ne']
  nlinarith [congrArg (fun x : ℝ => x * Real.cos t ^ 2) hn]

/-- A single independent p-bit has exactly the claimed Bhattacharyya coefficient. -/
theorem spin_affinity (t u : ℝ) (hct : 0 < Real.cos t) (hst : 0 < Real.sin t)
    (hcu : 0 < Real.cos u) (hsu : 0 < Real.sin u) :
    Real.sqrt (positive (field t)) * Real.sqrt (positive (field u)) +
    Real.sqrt (1 - positive (field t)) * Real.sqrt (1 - positive (field u)) = Real.cos (t-u) := by
  rw [spin_probability t hct hst, spin_probability u hcu hsu]
  have ht : 1 - Real.cos t ^ 2 = Real.sin t ^ 2 := by linarith [Real.cos_sq_add_sin_sq t]
  have hu : 1 - Real.cos u ^ 2 = Real.sin u ^ 2 := by linarith [Real.cos_sq_add_sin_sq u]
  rw [ht,hu,Real.sqrt_sq hct.le,Real.sqrt_sq hcu.le,Real.sqrt_sq hst.le,Real.sqrt_sq hsu.le,Real.cos_sub]

/-- Substituting theta = pi/4 - c*x gives the intended coordinate kernel. -/
theorem coordinate_affinity (c x y : ℝ)
    (hcx : 0 < Real.cos (Real.pi/4-c*x)) (hsx : 0 < Real.sin (Real.pi/4-c*x))
    (hcy : 0 < Real.cos (Real.pi/4-c*y)) (hsy : 0 < Real.sin (Real.pi/4-c*y)) :
    Real.sqrt (positive (field (Real.pi/4-c*x))) * Real.sqrt (positive (field (Real.pi/4-c*y))) +
    Real.sqrt (1-positive (field (Real.pi/4-c*x))) * Real.sqrt (1-positive (field (Real.pi/4-c*y))) =
    Real.cos (c*(x-y)) := by
  rw [spin_affinity _ _ hcx hsx hcy hsy]
  have h : Real.pi/4-c*x-(Real.pi/4-c*y) = -(c*(x-y)) := by ring
  rw [h,Real.cos_neg]

/-- For the actual c=1/4 and unit-vector coordinates, the angle lies strictly in (0, pi/2). -/
theorem encoded_angle (x : ℝ) (hx : -1 ≤ x) (hy : x ≤ 1) :
    0 < Real.pi/4-x/4 ∧ Real.pi/4-x/4 < Real.pi/2 := by
  constructor <;> linarith [Real.two_le_pi]

end WordEnergy.IsingEnsemble
#print axioms WordEnergy.IsingEnsemble.spin_probability
#print axioms WordEnergy.IsingEnsemble.spin_affinity
#print axioms WordEnergy.IsingEnsemble.coordinate_affinity
#print axioms WordEnergy.IsingEnsemble.encoded_angle



namespace WordEnergy.IsingEnsemble

/-- Points on a grid of stride 5 cannot be distinct neighbors when every coordinate offset is at most 4. -/
theorem stride_no_neighbor (i j k l : ℤ)
    (hx : -4 ≤ 5*k - 5*i ∧ 5*k - 5*i ≤ 4)
    (hy : -4 ≤ 5*l - 5*j ∧ 5*l - 5*j ≤ 4) : i = k ∧ j = l := by
  omega

end WordEnergy.IsingEnsemble
#print axioms WordEnergy.IsingEnsemble.stride_no_neighbor
