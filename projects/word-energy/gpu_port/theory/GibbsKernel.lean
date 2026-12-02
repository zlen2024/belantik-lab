import Mathlib.Analysis.SpecialFunctions.Log.Deriv

/-!
# Block Gibbs (heat-bath) kernel preserves the target law (finite state space)

For a positive target `π` on a finite set and a function `g` that records the part of the state that is NOT resampled
(`g x = g y` iff `x` and `y` differ only inside the resampled block), the heat-bath kernel
`K x y = [g y = g x] · π y / Z(g x)`, `Z c = ∑ z, [g z = c] π z`, is stochastic and reversible with respect to `π`, hence `π K = π`.
This is the algorithm-level statement behind the Gibbs-segment premise of `KernelComposition.lean`.

NOT proved: that THRML's `sample_states` (or its CUDA execution) implements this kernel, the colouring/ordering of blocks,
floating point, or mixing. Together with `MetropolisKernel.lean` it removes the three invariance premises at the algorithm level only.
-/

namespace GpuPort.Gibbs
open Finset

def step {n : ℕ} (K : Fin n → Fin n → ℝ) (μ : Fin n → ℝ) : Fin n → ℝ := fun j => ∑ i, μ i * K i j

theorem invariant_of_detailed_balance {n : ℕ} (K : Fin n → Fin n → ℝ) (π : Fin n → ℝ)
    (hrow : ∀ i, ∑ j, K i j = 1) (hdb : ∀ i j, π i * K i j = π j * K j i) : step K π = π := by
  funext j
  unfold step
  calc ∑ i, π i * K i j = ∑ i, π j * K j i := Finset.sum_congr rfl (fun i _ => hdb i j)
    _ = π j * ∑ i, K j i := by rw [Finset.mul_sum]
    _ = π j := by rw [hrow j]; ring

/-- Normaliser of the class `c` of the partition induced by `g`. -/
noncomputable def Z {n m : ℕ} (π : Fin n → ℝ) (g : Fin n → Fin m) (c : Fin m) : ℝ :=
  ∑ z, if g z = c then π z else 0

theorem Z_pos {n m : ℕ} (π : Fin n → ℝ) (hπ : ∀ x, 0 < π x) (g : Fin n → Fin m) (x : Fin n) : 0 < Z π g (g x) := by
  unfold Z
  have h : (if g x = g x then π x else 0) ≤ ∑ z, if g z = g x then π z else 0 :=
    Finset.single_le_sum (f := fun z => if g z = g x then π z else 0) (fun z _ => by
      by_cases hz : g z = g x
      · simp [hz, (hπ z).le]
      · simp [hz]) (Finset.mem_univ x)
  simp only [if_true] at h
  exact lt_of_lt_of_le (hπ x) h

noncomputable def kernel {n m : ℕ} (π : Fin n → ℝ) (g : Fin n → Fin m) (x y : Fin n) : ℝ :=
  if g y = g x then π y / Z π g (g x) else 0

theorem kernel_row_sum {n m : ℕ} (π : Fin n → ℝ) (hπ : ∀ x, 0 < π x) (g : Fin n → Fin m) (x : Fin n) :
    ∑ y, kernel π g x y = 1 := by
  have hz : Z π g (g x) ≠ 0 := (Z_pos π hπ g x).ne'
  unfold kernel
  have h1 : ∑ y : Fin n, (if g y = g x then π y / Z π g (g x) else 0)
      = (∑ y : Fin n, if g y = g x then π y else 0) * (Z π g (g x))⁻¹ := by
    rw [Finset.sum_mul]
    refine Finset.sum_congr rfl (fun y _ => ?_)
    by_cases h : g y = g x
    · rw [if_pos h, if_pos h, div_eq_mul_inv]
    · rw [if_neg h, if_neg h, zero_mul]
  rw [h1]
  show Z π g (g x) * (Z π g (g x))⁻¹ = 1
  exact mul_inv_cancel₀ hz

theorem kernel_detailed_balance {n m : ℕ} (π : Fin n → ℝ) (g : Fin n → Fin m) (x y : Fin n) :
    π x * kernel π g x y = π y * kernel π g y x := by
  unfold kernel
  by_cases h : g y = g x
  · rw [if_pos h, if_pos h.symm, h]
    ring
  · rw [if_neg h, if_neg (fun e => h e.symm)]
    ring

/-- The heat-bath (block Gibbs) kernel preserves the target law. -/
theorem gibbs_invariant {n m : ℕ} (π : Fin n → ℝ) (hπ : ∀ x, 0 < π x) (g : Fin n → Fin m) :
    step (kernel π g) π = π :=
  invariant_of_detailed_balance _ _ (kernel_row_sum π hπ g) (kernel_detailed_balance π g)

end GpuPort.Gibbs

#print axioms GpuPort.Gibbs.Z_pos
#print axioms GpuPort.Gibbs.kernel_row_sum
#print axioms GpuPort.Gibbs.kernel_detailed_balance
#print axioms GpuPort.Gibbs.gibbs_invariant
