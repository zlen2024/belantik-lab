import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

/-!
# Critic, Diagnostik D19 (article-split anchor contrast)

Source: `notes/SENSE_MECHANISM_GATE_PROTOCOL.md` §19.2 (freeze commit `4cee883`);
code `scripts/measure_anchor_contrast.py::r_scores` and `::one_direction` (commit `dbebed8`).

The score is `r(c) = ⟨P_c − m, d⟩ / ⟨(P_0 − P_1)/2, d⟩` with `m = (P_0 + P_1)/2`. For a fixed direction `d`
the map `x ↦ ⟨x, d⟩` is a linear functional, so we state everything for an arbitrary `f : E →ₗ[ℝ] ℝ` on a real
vector space `E` (profiles live in `ℝ^V`; `f = ⟨·, d_A⟩`). `P_0, P_1` are the origin profiles of the SAME half on
which `r` is evaluated (the code uses `B0, B1` with `d` from half A).

* `r_mixture`: a mixture `p•P_0 + (1−p)•P_1` has `r = 2p − 1` whenever the denominator is nonzero, for ANY `f`
  (so for any direction `d`, including a noisy one estimated on the other half).
* `abs_r_mixture_le_one`: for `p ∈ [0,1]`, `|r| ≤ 1`.
* `not_mixture_of_one_lt_abs`: `|r(c)| > 1` implies `c` is not a mixture of `P_0, P_1` with weight in `[0,1]`.
* `abs_R_le_one_of_mixtures`: the target score `R = (r(c_0) − r(c_1))/2` satisfies `|R| ≤ 1` whenever both selected
  candidates are such mixtures; so `R > 1` certifies that at least one selected candidate is not a mixture.
* `r_smul_dir`: `r` is invariant under rescaling the direction (`f ↦ k•f`, `k ≠ 0`).
* `r_den_zero`: with a zero denominator Lean's division gives `0` (the code returns NaN); no bound holds near zero.

Exact linear algebra over `ℝ` only. Nothing about floating point, sampling noise, article splits, selection,
IB training, R4 or hardware.
-/

namespace WordEnergy.D19Critic

variable {E : Type*} [AddCommGroup E] [Module ℝ E]

/-- D19 contrast score of candidate profile `c` relative to origin profiles `P0, P1` along functional `f`. -/
noncomputable def r (f : E →ₗ[ℝ] ℝ) (P0 P1 c : E) : ℝ :=
  f (c - (1/2 : ℝ) • (P0 + P1)) / f ((1/2 : ℝ) • (P0 - P1))

theorem r_mixture (f : E →ₗ[ℝ] ℝ) (P0 P1 : E) (p : ℝ) (h : f (P0 - P1) ≠ 0) :
    r f P0 P1 (p • P0 + (1 - p) • P1) = 2 * p - 1 := by
  unfold r
  have h' : f P0 - f P1 ≠ 0 := by simpa [map_sub] using h
  simp only [map_sub, map_add, map_smul, smul_eq_mul]
  field_simp
  ring

theorem abs_r_mixture_le_one (f : E →ₗ[ℝ] ℝ) (P0 P1 : E) (p : ℝ) (h : f (P0 - P1) ≠ 0)
    (hp0 : 0 ≤ p) (hp1 : p ≤ 1) : |r f P0 P1 (p • P0 + (1 - p) • P1)| ≤ 1 := by
  rw [r_mixture f P0 P1 p h, abs_le]
  constructor <;> linarith

theorem not_mixture_of_one_lt_abs (f : E →ₗ[ℝ] ℝ) (P0 P1 c : E) (h : f (P0 - P1) ≠ 0)
    (hc : 1 < |r f P0 P1 c|) : ¬ ∃ p : ℝ, 0 ≤ p ∧ p ≤ 1 ∧ c = p • P0 + (1 - p) • P1 := by
  rintro ⟨p, hp0, hp1, rfl⟩
  exact absurd (abs_r_mixture_le_one f P0 P1 p h hp0 hp1) (not_le.mpr hc)

theorem abs_R_le_one_of_mixtures (f : E →ₗ[ℝ] ℝ) (P0 P1 : E) (p q : ℝ) (h : f (P0 - P1) ≠ 0)
    (hp0 : 0 ≤ p) (hp1 : p ≤ 1) (hq0 : 0 ≤ q) (hq1 : q ≤ 1) :
    |(r f P0 P1 (p • P0 + (1 - p) • P1) - r f P0 P1 (q • P0 + (1 - q) • P1)) / 2| ≤ 1 := by
  rw [r_mixture f P0 P1 p h, r_mixture f P0 P1 q h, abs_le]
  constructor <;> linarith

theorem r_smul_dir (f : E →ₗ[ℝ] ℝ) (P0 P1 c : E) (k : ℝ) (hk : k ≠ 0) :
    r (k • f) P0 P1 c = r f P0 P1 c := by
  unfold r
  simp only [LinearMap.smul_apply, smul_eq_mul]
  exact mul_div_mul_left _ _ hk

theorem r_den_zero (f : E →ₗ[ℝ] ℝ) (P0 P1 c : E) (h : f (P0 - P1) = 0) : r f P0 P1 c = 0 := by
  unfold r
  simp [map_smul, h]

/-- Known-answer instance: in `ℝ` with `f = id`, `P0 = 1`, `P1 = 0`, the candidate `3` has `r = 5 > 1`. -/
example : r (LinearMap.id : ℝ →ₗ[ℝ] ℝ) 1 0 3 = 5 := by
  unfold r; norm_num

end WordEnergy.D19Critic
