import Mathlib.Analysis.SpecialFunctions.Log.Deriv

/-!
# GPU port: the CF residual guard is sufficient

Critic round 7 (Opus 5.5). `swap_guard.assert_cf_flip_residual_invariant` rejects a ladder
unless, for every rung and every cluster-flip set `F`, the residual
`R(s) = ∑ cᵢ sᵢ + ∑ c_xy s_x s_y` (gadget minus embedded logical log-weight) has zero
single-spin coefficients on `F` and zero pair coefficients on pairs with exactly one end in `F`.

1. `residual_flip_invariant`: under these conditions `R (flip F s) = R s` for every real
   state `s` (in particular every `±1` state).
2. `cf_logratio_eq`: hence, if the full log-weight is `logical + R`, the CF log-ratio computed
   with the full log-weight equals the one computed with the logical log-weight.

NOT proved: necessity of the conditions (monomial independence), that `cf_sets` lists the
intended spins, that the Python coefficient extraction matches this formula, floating-point
behaviour, or that the CF move with this acceptance preserves the gadget law (an involutive
deterministic proposal with Metropolis acceptance; not formalised here).
-/

namespace GpuPort

/-- Flip the spins in `F`. -/
def flipSet {n : ℕ} (F : Finset (Fin n)) (s : Fin n → ℝ) : Fin n → ℝ :=
  fun i => if i ∈ F then -s i else s i

/-- Residual log-weight with biases `b` and pair couplings `J` on edges `e`. -/
def residualLW {n m : ℕ} (b : Fin n → ℝ) (e : Fin m → Fin n × Fin n) (J : Fin m → ℝ)
    (s : Fin n → ℝ) : ℝ :=
  ∑ i, b i * s i + ∑ k, J k * (s (e k).1 * s (e k).2)

theorem residual_flip_invariant {n m : ℕ} (b : Fin n → ℝ) (e : Fin m → Fin n × Fin n)
    (J : Fin m → ℝ) (F : Finset (Fin n)) (s : Fin n → ℝ)
    (hb : ∀ i ∈ F, b i = 0)
    (hJ : ∀ k, (((e k).1 ∈ F ↔ (e k).2 ∈ F)) ∨ J k = 0) :
    residualLW b e J (flipSet F s) = residualLW b e J s := by
  unfold residualLW
  congr 1
  · apply Finset.sum_congr rfl
    intro i _
    by_cases hi : i ∈ F
    · simp [flipSet, hi, hb i hi]
    · simp [flipSet, hi]
  · apply Finset.sum_congr rfl
    intro k _
    rcases hJ k with h | h
    · by_cases h1 : (e k).1 ∈ F
      · have h2 : (e k).2 ∈ F := h.mp h1
        simp [flipSet, h1, h2]
      · have h2 : (e k).2 ∉ F := fun h2 => h1 (h.mpr h2)
        simp [flipSet, h1, h2]
    · simp [h]

theorem cf_logratio_eq (logical R : (Fin n → ℝ) → ℝ) (F : Finset (Fin n)) (s : Fin n → ℝ)
    (hR : R (flipSet F s) = R s) :
    (logical (flipSet F s) + R (flipSet F s)) - (logical s + R s)
      = logical (flipSet F s) - logical s := by
  rw [hR]
  ring

end GpuPort

#print axioms GpuPort.residual_flip_invariant
#print axioms GpuPort.cf_logratio_eq
