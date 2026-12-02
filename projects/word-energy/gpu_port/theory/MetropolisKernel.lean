import Mathlib.Analysis.SpecialFunctions.Log.Deriv

/-!
# Metropolis kernel with an involutive proposal preserves the target law (finite state space)

This discharges the cluster-flip and replica-swap premises of `KernelComposition.lean` at the level of the ALGORITHM:
for a positive target `π` on a finite set and an involution `f` (`f (f x) = x`), the kernel
`K x y = [y = f x ∧ f x ≠ x] · min 1 (π (f x) / π x) + [y = x] · (1 - [f x ≠ x] · min 1 (π (f x) / π x))`
is stochastic and satisfies detailed balance, hence `π K = π`.
Cluster flip (flip the 6 leaves and their internal auxiliaries) and the PT swap (exchange the contents of two adjacent rungs, with the
product-rung target) are involutions of this kind.

NOT proved: that the Python/JAX/CUDA code implements this kernel (checked only by bitwise comparison with the reference on tested cases);
invariance of the Gibbs sweep (a library kernel); floating point; mixing; or model performance.
-/

namespace GpuPort.MH
open Finset

def step {n : ℕ} (K : Fin n → Fin n → ℝ) (μ : Fin n → ℝ) : Fin n → ℝ := fun j => ∑ i, μ i * K i j

theorem invariant_of_detailed_balance {n : ℕ} (K : Fin n → Fin n → ℝ) (π : Fin n → ℝ)
    (hrow : ∀ i, ∑ j, K i j = 1) (hdb : ∀ i j, π i * K i j = π j * K j i) : step K π = π := by
  funext j
  unfold step
  calc ∑ i, π i * K i j = ∑ i, π j * K j i := Finset.sum_congr rfl (fun i _ => hdb i j)
    _ = π j * ∑ i, K j i := by rw [Finset.mul_sum]
    _ = π j := by rw [hrow j]; ring

theorem mh_flow (a b : ℝ) (ha : 0 < a) (hb : 0 < b) : a * min 1 (b / a) = b * min 1 (a / b) := by
  rcases le_total a b with h | h
  · rw [min_eq_left ((one_le_div ha).mpr h), min_eq_right ((div_le_one hb).mpr h)]
    field_simp
  · rw [min_eq_right ((div_le_one ha).mpr h), min_eq_left ((one_le_div hb).mpr h)]
    field_simp

/-- Acceptance probability of the involutive proposal. -/
noncomputable def acc {n : ℕ} (π : Fin n → ℝ) (f : Fin n → Fin n) (i : Fin n) : ℝ :=
  if f i = i then 0 else min 1 (π (f i) / π i)

noncomputable def kernel {n : ℕ} (π : Fin n → ℝ) (f : Fin n → Fin n) (i j : Fin n) : ℝ :=
  (if j = f i ∧ f i ≠ i then acc π f i else 0) + (if j = i then 1 - acc π f i else 0)

theorem kernel_row_sum {n : ℕ} (π : Fin n → ℝ) (f : Fin n → Fin n) (i : Fin n) :
    ∑ j, kernel π f i j = 1 := by
  unfold kernel
  rw [Finset.sum_add_distrib]
  by_cases h : f i = i
  · simp [h, acc]
  · have : ∑ j : Fin n, (if j = f i ∧ f i ≠ i then acc π f i else 0) = acc π f i := by
      have e : ∀ j : Fin n, (if j = f i ∧ f i ≠ i then acc π f i else 0) = (if j = f i then acc π f i else 0) := by
        intro j; simp [h]
      simp [e]
    rw [this]; simp

theorem kernel_detailed_balance {n : ℕ} (π : Fin n → ℝ) (hπ : ∀ x, 0 < π x) (f : Fin n → Fin n) (hf : ∀ x, f (f x) = x)
    (i j : Fin n) : π i * kernel π f i j = π j * kernel π f j i := by
  by_cases hij : j = i
  · subst hij; rfl
  · have hji : i ≠ j := fun h => hij h.symm
    unfold kernel
    simp only [hij, hji, ite_false, add_zero]
    by_cases hj : j = f i
    · have hi : i = f j := by rw [hj, hf]
      have hne : f i ≠ i := by intro h; apply hij; rw [hj, h]
      have hne' : f j ≠ j := by intro h; apply hji; rw [hi, h]
      rw [if_pos ⟨hj, hne⟩, if_pos ⟨hi, hne'⟩]
      have a1 : acc π f i = min 1 (π j / π i) := by unfold acc; rw [if_neg hne, ← hj]
      have a2 : acc π f j = min 1 (π i / π j) := by unfold acc; rw [if_neg hne', ← hi]
      rw [a1, a2]
      exact mh_flow (π i) (π j) (hπ i) (hπ j)
    · have hi : ¬ (i = f j) := by intro h; apply hj; rw [h, hf]
      rw [if_neg (fun h => hj h.1), if_neg (fun h => hi h.1)]
      simp

/-- Metropolis with an involutive proposal preserves the target law. -/
theorem mh_involution_invariant {n : ℕ} (π : Fin n → ℝ) (hπ : ∀ x, 0 < π x) (f : Fin n → Fin n) (hf : ∀ x, f (f x) = x) :
    step (kernel π f) π = π :=
  invariant_of_detailed_balance _ _ (kernel_row_sum π f) (kernel_detailed_balance π hπ f hf)

end GpuPort.MH

#print axioms GpuPort.MH.invariant_of_detailed_balance
#print axioms GpuPort.MH.kernel_row_sum
#print axioms GpuPort.MH.kernel_detailed_balance
#print axioms GpuPort.MH.mh_involution_invariant
