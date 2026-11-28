import WordEnergy.Boltzmann

/-!
# Critic, Pindaan 14 R3 (label-free rotation of the B2 teacher split)

Source: `notes/SENSE_MECHANISM_GATE_PROTOCOL.md` §14.1 and §14.4; code `scripts/run_ising_b_rotation.py::rotate_teacher`,
`::decide`; tests `tests/test_ising_b_rotation.py::test_geometry`.

* **Q1 (`rot_norm_sq`, `rot_inner_u`, `rot_midpoint`).** In `ℝⁿ` (as `Fin n → ℝ`, dot product), with `|u| = 1`, `|r| = 1`,
  `u·r = 0` and `D' = c • (cos θ • u + sin θ • r)`: `|D'|² = c²`, `D'·u = c cos θ`, and the midpoint of
  `m + D'`, `m − D'` is `m`. So the rotated teacher keeps the midpoint and split magnitude and its split makes angle θ with the
  original split direction (for `c > 0`), exactly as the frozen design says. Geometry in the 21-d `t` space only: it says
  nothing about the emission-space angle (`e·t` is a linear map that is not an isometry) or about AUC.
* **Q2 (`flip_bound`).** If two families agree off a finite set `F ⊆ S` and differ by at most `δ` on `F`, their sums over
  `S` differ by at most `δ · |F|`. Applied to Pindaan 14: the pooled partial mean is over 9 points × 10 centers = 90
  per-center AUCs, each in `[0, 1]`; the frozen gap from `+.015` to the `+.03` margin is `.015`, so (with δ = .5, the largest
  bimodal flip .5 → 1) at least `⌈.015 · 90 / .5⌉ = 3` per-center flips separate the observed verdict from
  `ib_adds_beyond_teacher` (`flips_needed`). The margin is therefore 2–3 centres wide, not a large effect.
* **Q3 (`pooled_eq_mean_of_seed_means`).** With 3 partial points per seed, the pooled mean equals the mean of the three
  per-seed means; with the logged values (+.065, −.031, +.012) this is +.0153.

Finite real identities only. Nothing about JAX, distillation, IB training, finite-sample AUC or hardware.
-/

namespace WordEnergy.IsingBP14Critic

open Real

/-! Vectors are `Fin n → ℝ` with the dot product `∑ i, x i * y i` (the code's 21-d `t` space, `n = 21`); this avoids
`InnerProductSpace` imports that are not built in the pinned local Mathlib cache. -/

/-- Q1a: the rotated split keeps its magnitude: `∑ (c (cos θ u + sin θ r))² = c²`. -/
theorem rot_norm_sq {n : ℕ} (u r : Fin n → ℝ) (c θ : ℝ) (hu : ∑ i, u i ^ 2 = 1) (hr : ∑ i, r i ^ 2 = 1)
    (hur : ∑ i, u i * r i = 0) :
    ∑ i, (c * (Real.cos θ * u i + Real.sin θ * r i)) ^ 2 = c ^ 2 := by
  have h : ∀ i, (c * (Real.cos θ * u i + Real.sin θ * r i)) ^ 2
      = (c ^ 2 * Real.cos θ ^ 2) * u i ^ 2 + (2 * c ^ 2 * Real.cos θ * Real.sin θ) * (u i * r i)
        + (c ^ 2 * Real.sin θ ^ 2) * r i ^ 2 := fun i => by ring
  rw [Finset.sum_congr rfl (fun i _ => h i), Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.mul_sum,
    ← Finset.mul_sum, ← Finset.mul_sum, hu, hr, hur]
  have := Real.cos_sq_add_sin_sq θ
  linear_combination c ^ 2 * this

/-- Q1b: inner product with the original unit direction is `c cos θ` (angle θ when `c > 0`). -/
theorem rot_inner_u {n : ℕ} (u r : Fin n → ℝ) (c θ : ℝ) (hu : ∑ i, u i ^ 2 = 1) (hur : ∑ i, u i * r i = 0) :
    ∑ i, (c * (Real.cos θ * u i + Real.sin θ * r i)) * u i = c * Real.cos θ := by
  have h : ∀ i, (c * (Real.cos θ * u i + Real.sin θ * r i)) * u i
      = (c * Real.cos θ) * u i ^ 2 + (c * Real.sin θ) * (u i * r i) := fun i => by ring
  rw [Finset.sum_congr rfl (fun i _ => h i), Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum, hu, hur]
  ring

/-- Q1c: the midpoint is kept, coordinatewise. -/
theorem rot_midpoint (m d : ℝ) : ((m + d) + (m - d)) / 2 = m := by ring

/-- Q2: sums of two families that differ only on `F ⊆ S`, by at most `δ` there, differ by at most `δ · |F|`. -/
theorem flip_bound {ι : Type*} [DecidableEq ι] (S F : Finset ι) (a b : ι → ℝ) (δ : ℝ) (hF : F ⊆ S)
    (hoff : ∀ i ∈ S \ F, a i = b i) (hon : ∀ i ∈ F, |a i - b i| ≤ δ) :
    |(∑ i ∈ S, a i) - (∑ i ∈ S, b i)| ≤ δ * F.card := by
  rw [← Finset.sum_sub_distrib, ← Finset.sum_sdiff hF]
  have h0 : (∑ i ∈ S \ F, (a i - b i)) = 0 := Finset.sum_eq_zero (fun i hi => by rw [hoff i hi, sub_self])
  rw [h0, zero_add]
  calc |∑ i ∈ F, (a i - b i)| ≤ ∑ i ∈ F, |a i - b i| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ _i ∈ F, δ := Finset.sum_le_sum hon
    _ = δ * F.card := by rw [Finset.sum_const, nsmul_eq_mul]; ring

/-- Q2 corollary: closing the gap `.015` in a mean over 90 per-center AUCs with flips of size ≤ .5 needs ≥ 3 flips. -/
theorem flips_needed (k : ℕ) (h : (0.015 : ℝ) * 90 ≤ (1 / 2 : ℝ) * k) : 3 ≤ k := by
  have : (2.7 : ℝ) ≤ k := by linarith
  have hk : (2 : ℝ) < k := by linarith
  exact_mod_cast (show 2 < k by exact_mod_cast hk)

/-- Q3: pooled mean of 3 × 3 values equals the mean of the per-seed means. -/
theorem pooled_eq_mean_of_seed_means (x : Fin 3 → Fin 3 → ℝ) :
    (∑ s, ∑ j, x s j) / 9 = (∑ s, ((∑ j, x s j) / 3)) / 3 := by
  simp only [Fin.sum_univ_three]; ring

/-- Q3 with the logged per-seed means. -/
example : ((0.065 : ℝ) + (-0.031) + 0.012) / 3 < 0.03 := by norm_num

/-- Non-vacuity for Q1: `u = (1, 0)`, `r = (0, 1)` in `Fin 2 → ℝ` satisfy the hypotheses. -/
example : (∑ i : Fin 2, (![1, 0] : Fin 2 → ℝ) i ^ 2 = 1) ∧ (∑ i : Fin 2, (![0, 1] : Fin 2 → ℝ) i ^ 2 = 1) ∧
    (∑ i : Fin 2, (![1, 0] : Fin 2 → ℝ) i * (![0, 1] : Fin 2 → ℝ) i = 0) := by
  simp [Fin.sum_univ_two]

end WordEnergy.IsingBP14Critic
