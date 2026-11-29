import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# R5c critic (Pindaan 25): the degeneracy gate cannot be passed on extreme posteriors, even by a perfect sampler

Source: `notes/SENSE_MECHANISM_GATE_PROTOCOL.md` §R5c.3–R5c.4 (freeze `a38029f`); code `scripts/run_r5b_pt.py::stats_fc`
(`degenerate = pooled variance of the cold-slot h readout is 0`) and `scripts/run_r5_thrml.py::chain_stats`.

Claims checked here (encoded claims only; not the sampler, the JAX code, or the exact posterior numbers):
1. `union_bound_minority`: on a finite path space, if each of `N` readouts is in the minority mode with probability
   exactly `r` (any dependence allowed, i.e. any sampler whose every readout is exactly at the target), then
   P(at least one minority readout) ≤ N r. A window is non-degenerate only if at least one minority readout occurs.
2. `bernoulli_lower`: for independent readouts, P(no minority readout) = (1 - r)^N ≥ 1 - N r.
3. `plugin_se_zero`: if all chain means are equal, the plug-in sum of squared deviations is zero, so the R5c z-score
   `(mean - exact)/se` is undefined and carries no information about the minority mass.
4. `instance_window`: N = 64000 and r = 5.768e-9 (window 20261222:pure:c10:k4) give N r < 4e-4.
-/

namespace WordEnergy.R5cCritic

/-- Union bound on a finite path space `Ω` with probability weights `w`. -/
theorem union_bound_minority {Ω : Type*} [Fintype Ω] (w : Ω → ℝ) (hw : ∀ ω, 0 ≤ w ω)
    (A : ℕ → Ω → Prop) [∀ t ω, Decidable (A t ω)] (N : ℕ) (r : ℝ)
    (hA : ∀ t ∈ Finset.range N, (∑ ω, if A t ω then w ω else 0) = r) :
    (∑ ω, if (∃ t ∈ Finset.range N, A t ω) then w ω else 0) ≤ N * r := by
  classical
  have hnn : ∀ ω, ∀ u ∈ Finset.range N, 0 ≤ (if A u ω then w ω else 0) := by
    intro ω u _; split_ifs
    · exact hw ω
    · exact le_refl 0
  have key : ∀ ω, (if (∃ t ∈ Finset.range N, A t ω) then w ω else 0)
      ≤ ∑ t ∈ Finset.range N, (if A t ω then w ω else 0) := by
    intro ω
    split_ifs with h
    · obtain ⟨t, ht, hAt⟩ := h
      have := Finset.single_le_sum (hnn ω) ht
      simpa [hAt] using this
    · exact Finset.sum_nonneg (hnn ω)
  calc (∑ ω, if (∃ t ∈ Finset.range N, A t ω) then w ω else 0)
      ≤ ∑ ω, ∑ t ∈ Finset.range N, (if A t ω then w ω else 0) :=
        Finset.sum_le_sum (fun ω _ => key ω)
    _ = ∑ t ∈ Finset.range N, ∑ ω, (if A t ω then w ω else 0) := Finset.sum_comm
    _ = ∑ _t ∈ Finset.range N, r := Finset.sum_congr rfl hA
    _ = N * r := by simp

/-- Bernoulli: for independent readouts, P(no minority readout) = (1 - r)^N ≥ 1 - N r. -/
theorem bernoulli_lower (r : ℝ) (_hr0 : 0 ≤ r) (hr1 : r ≤ 1) (N : ℕ) : 1 - N * r ≤ (1 - r) ^ N := by
  have h := one_add_mul_le_pow (a := -r) (by linarith) N
  have e : (1 : ℝ) + -r = 1 - r := by ring
  rw [e] at h; linarith

/-- If all chain means equal `c`, the plug-in sum of squared deviations from their average is zero. -/
theorem plugin_se_zero {C : ℕ} (hC : 0 < C) (m : Fin C → ℝ) (c : ℝ) (hm : ∀ i, m i = c) :
    ∑ i, (m i - (∑ j, m j) / C) ^ 2 = 0 := by
  have hCr : (C : ℝ) ≠ 0 := by exact_mod_cast hC.ne'
  have hd : (C : ℝ) * c / C = c := by field_simp
  simp [hm, hd]

/-- Numeric instance for window 20261222:pure:c10:k4 (exact minority mass 5.768e-9, N = 32 × 2000). -/
theorem instance_window : (64000 : ℝ) * 5.768e-9 < 4e-4 := by norm_num

end WordEnergy.R5cCritic

#print axioms WordEnergy.R5cCritic.union_bound_minority
#print axioms WordEnergy.R5cCritic.bernoulli_lower
#print axioms WordEnergy.R5cCritic.plugin_se_zero
#print axioms WordEnergy.R5cCritic.instance_window
