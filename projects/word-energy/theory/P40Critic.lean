import Mathlib.Analysis.SpecialFunctions.Log.Deriv

/-!
# P40 critic: two-basin trapping bias and single-posterior error propagation

Source: P40 (Pindaan 40, `notes/SENSE_MECHANISM_GATE_PROTOCOL.md`, freeze `3a1ac4f`), hard window seed 17, t = 5,
center 150, cues (53, 1716). Exact posterior r = m·r_B + (1-m)·r_A over a two-basin split of the logical state space
(basin B = 6-leaf cluster of cue 1716 flipped). If a fraction f of the sampler's time sits in B (trapped chains) and each
basin is sampled correctly inside, the estimate is f·r_B + (1-f)·r_A.
Claims (real arithmetic only; nothing here proves mixing, the trapped fraction, or anything about JAX/THRML code):
1. `two_basin_bias`: estimate - exact = (f - m)(r_B - r_A).
2. `two_basin_bias_abs_le`: for r_A, r_B ∈ [0,1], |estimate - exact| ≤ |f - m|.
3. `trapped_fraction`: if r_B ≠ r_A, f = m + (estimate - exact)/(r_B - r_A)  (inverts the measured bias into f).
4. `single_error_sum`: in the G3Linear minibatch error Σ cᵢ (sᵢ - rᵢ)(v₀ᵢ - v₁ᵢ), if only posterior j is wrong,
   the error is exactly c_j (s_j - r_j)(v₀_j - v₁_j)  (so one biased posterior enters the gradient error alone).
-/

namespace WordEnergy.P40Critic

theorem two_basin_bias (f m rA rB : ℝ) :
    (f * rB + (1 - f) * rA) - (m * rB + (1 - m) * rA) = (f - m) * (rB - rA) := by ring

theorem two_basin_bias_abs_le {f m rA rB : ℝ} (hA0 : 0 ≤ rA) (hA1 : rA ≤ 1) (hB0 : 0 ≤ rB) (hB1 : rB ≤ 1) :
    |(f * rB + (1 - f) * rA) - (m * rB + (1 - m) * rA)| ≤ |f - m| := by
  rw [two_basin_bias, abs_mul]
  have h : |rB - rA| ≤ 1 := abs_le.mpr ⟨by linarith, by linarith⟩
  calc |f - m| * |rB - rA| ≤ |f - m| * 1 := mul_le_mul_of_nonneg_left h (abs_nonneg _)
    _ = |f - m| := mul_one _

theorem trapped_fraction {f m rA rB : ℝ} (h : rB ≠ rA) :
    f = m + ((f * rB + (1 - f) * rA) - (m * rB + (1 - m) * rA)) / (rB - rA) := by
  rw [two_basin_bias]
  have h' : rB - rA ≠ 0 := sub_ne_zero.mpr h
  field_simp; ring

theorem single_error_sum {n : ℕ} (c r s v₀ v₁ : Fin n → ℝ) (j : Fin n) (hj : ∀ i, i ≠ j → s i = r i) :
    ∑ i, c i * (s i - r i) * (v₀ i - v₁ i) = c j * (s j - r j) * (v₀ j - v₁ j) := by
  rw [Finset.sum_eq_single j]
  · intro i _ hi; rw [hj i hi]; ring
  · intro h; exact absurd (Finset.mem_univ j) h

end WordEnergy.P40Critic
