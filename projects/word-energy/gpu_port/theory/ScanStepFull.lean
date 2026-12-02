import Mathlib.Analysis.SpecialFunctions.Log.Deriv

/-!
# GPU port: a full scan step (block Gibbs sweep, CF flips, replica swaps) preserves π

Critic round 9 (Opus 5.5). `ScanInvariantMH.scan_step_invariant` kept the Gibbs sweep as a
premise `hG`; `GibbsKernel.lean` (Sonnet) proves that one heat-bath block update preserves π.
This file removes the premise: a sweep is any list of heat-bath block kernels (each block given
by a map `g` recording the spins that are NOT resampled), followed by any list of Metropolis
moves with involutive proposals whose acceptance uses `exp (min 0 δ)` with `δ` equal to the
full log-weight difference. The whole step preserves `π = exp ∘ lw` with no remaining premise
except those on the moves (`hinv`, `hdiff`), which `CFResidual.lean` / `SwapAndPadding.lean`
supply at the algebra level.

Lean files in `gpu_port/theory/` are not a Lake library, so the needed lemmas of
`GibbsKernel.lean` and `ScanInvariantMH.lean` are restated and re-proved here.

NOT proved: that THRML's `sample_states`, the JAX scan or CUDA implement these kernels or this
order (only checked by bitwise comparison with the reference on tested cases); the colouring of
blocks; floating-point arithmetic; RNG; mixing or convergence rates; model performance.
-/

namespace GpuPort.Full
open Finset

def step {n : ℕ} (K : Fin n → Fin n → ℝ) (μ : Fin n → ℝ) : Fin n → ℝ := fun j => ∑ i, μ i * K i j

def stepAll {n : ℕ} (Ks : List (Fin n → Fin n → ℝ)) (μ : Fin n → ℝ) : Fin n → ℝ :=
  Ks.foldl (fun ν K => step K ν) μ

theorem stepAll_invariant {n : ℕ} (π : Fin n → ℝ) :
    ∀ Ks : List (Fin n → Fin n → ℝ), (∀ K ∈ Ks, step K π = π) → stepAll Ks π = π
  | [], _ => rfl
  | K :: Ks, h => by
      have hK : step K π = π := h K (by simp)
      have hrest : ∀ K' ∈ Ks, step K' π = π := fun K' hK' => h K' (by simp [hK'])
      show List.foldl (fun ν K => step K ν) (step K π) Ks = π
      rw [hK]
      exact stepAll_invariant π Ks hrest

theorem invariant_of_detailed_balance {n : ℕ} (K : Fin n → Fin n → ℝ) (π : Fin n → ℝ)
    (hrow : ∀ i, ∑ j, K i j = 1) (hdb : ∀ i j, π i * K i j = π j * K j i) : step K π = π := by
  funext j
  unfold step
  calc ∑ i, π i * K i j = ∑ i, π j * K j i := Finset.sum_congr rfl (fun i _ => hdb i j)
    _ = π j * ∑ i, K j i := by rw [Finset.mul_sum]
    _ = π j := by rw [hrow j]; ring

/-! ### Heat-bath block kernel (as in `GibbsKernel.lean`) -/

noncomputable def Z {n m : ℕ} (π : Fin n → ℝ) (g : Fin n → Fin m) (c : Fin m) : ℝ :=
  ∑ z, if g z = c then π z else 0

theorem Z_pos {n m : ℕ} (π : Fin n → ℝ) (hπ : ∀ x, 0 < π x) (g : Fin n → Fin m) (x : Fin n) :
    0 < Z π g (g x) := by
  unfold Z
  have h : (if g x = g x then π x else 0) ≤ ∑ z, if g z = g x then π z else 0 :=
    Finset.single_le_sum (f := fun z => if g z = g x then π z else 0) (fun z _ => by
      by_cases hz : g z = g x
      · simp [hz, (hπ z).le]
      · simp [hz]) (Finset.mem_univ x)
  simp only [ite_true] at h
  exact lt_of_lt_of_le (hπ x) h

noncomputable def heat {n m : ℕ} (π : Fin n → ℝ) (g : Fin n → Fin m) (x y : Fin n) : ℝ :=
  if g y = g x then π y / Z π g (g x) else 0

theorem heat_invariant {n m : ℕ} (π : Fin n → ℝ) (hπ : ∀ x, 0 < π x) (g : Fin n → Fin m) :
    step (heat π g) π = π := by
  apply invariant_of_detailed_balance
  · intro x
    have hz : Z π g (g x) ≠ 0 := (Z_pos π hπ g x).ne'
    unfold heat
    have h1 : ∑ y : Fin n, (if g y = g x then π y / Z π g (g x) else 0)
        = (∑ y : Fin n, if g y = g x then π y else 0) * (Z π g (g x))⁻¹ := by
      rw [Finset.sum_mul]
      refine Finset.sum_congr rfl (fun y _ => ?_)
      by_cases h : g y = g x
      · simp only [h, ite_true, div_eq_mul_inv]
      · simp only [h, ite_false, zero_mul]
    rw [h1]
    show Z π g (g x) * (Z π g (g x))⁻¹ = 1
    exact mul_inv_cancel₀ hz
  · intro x y
    unfold heat
    by_cases h : g y = g x
    · simp only [h, ite_true]
      ring
    · have h' : ¬ g x = g y := fun e => h e.symm
      simp only [h, h', ite_false, mul_zero]

/-! ### Metropolis kernel with involutive proposal (as in `ScanInvariantMH.lean`) -/

theorem mh_flow (a b : ℝ) (ha : 0 < a) (hb : 0 < b) : a * min 1 (b / a) = b * min 1 (a / b) := by
  rcases le_total a b with h | h
  · rw [min_eq_left ((one_le_div ha).mpr h), min_eq_right ((div_le_one hb).mpr h)]
    field_simp
  · rw [min_eq_right ((div_le_one ha).mpr h), min_eq_left ((one_le_div hb).mpr h)]
    field_simp

noncomputable def accR {n : ℕ} (ρ : Fin n → ℝ) (f : Fin n → Fin n) (i : Fin n) : ℝ :=
  if f i = i then 0 else min 1 (ρ i)

noncomputable def kernelR {n : ℕ} (ρ : Fin n → ℝ) (f : Fin n → Fin n) (i j : Fin n) : ℝ :=
  (if j = f i ∧ f i ≠ i then accR ρ f i else 0) + (if j = i then 1 - accR ρ f i else 0)

theorem kernelR_invariant {n : ℕ} (π ρ : Fin n → ℝ) (hπ : ∀ x, 0 < π x)
    (f : Fin n → Fin n) (hf : ∀ x, f (f x) = x) (hρ : ∀ x, f x ≠ x → ρ x = π (f x) / π x) :
    step (kernelR ρ f) π = π := by
  apply invariant_of_detailed_balance
  · intro i
    unfold kernelR
    rw [Finset.sum_add_distrib]
    by_cases h : f i = i
    · simp [h, accR]
    · have e : ∀ j : Fin n, (if j = f i ∧ f i ≠ i then accR ρ f i else 0)
          = (if j = f i then accR ρ f i else 0) := by
        intro j; simp [h]
      simp only [e, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
      ring
  · intro i j
    by_cases hij : j = i
    · subst hij; rfl
    · have hji : i ≠ j := fun h => hij h.symm
      unfold kernelR
      simp only [hij, hji, ite_false, add_zero]
      by_cases hj : j = f i
      · have hi : i = f j := by rw [hj, hf]
        have hne : f i ≠ i := by intro h; apply hij; rw [hj, h]
        have hne' : f j ≠ j := by intro h; apply hji; rw [hi, h]
        have c1 : (j = f i ∧ f i ≠ i) := ⟨hj, hne⟩
        have c2 : (i = f j ∧ f j ≠ j) := ⟨hi, hne'⟩
        rw [if_pos c1, if_pos c2]
        have a1 : accR ρ f i = min 1 (π j / π i) := by
          unfold accR; simp only [hne, ite_false]; rw [hρ i hne, ← hj]
        have a2 : accR ρ f j = min 1 (π i / π j) := by
          unfold accR; simp only [hne', ite_false]; rw [hρ j hne', ← hi]
        rw [a1, a2]
        exact mh_flow (π i) (π j) (hπ i) (hπ j)
      · have hi : ¬ (i = f j) := by intro h; apply hj; rw [h, hf]
        have c1 : ¬ (j = f i ∧ f i ≠ i) := fun h => hj h.1
        have c2 : ¬ (i = f j ∧ f j ≠ j) := fun h => hi h.1
        simp only [c1, c2, ite_false, mul_zero]

theorem exp_min_zero (d : ℝ) : Real.exp (min 0 d) = min 1 (Real.exp d) := by
  rcases le_total 0 d with h | h
  · rw [min_eq_left h, Real.exp_zero, min_eq_left (Real.one_le_exp h)]
  · rw [min_eq_right h, min_eq_right (Real.exp_le_one_iff.mpr h)]

/-! ### The full step -/

/-- One full scan step: a sweep of heat-bath block updates (any list of blocks, each given by
the map `g` of spins it keeps), then any list of CF/swap Metropolis moves whose code-level
threshold is `exp (min 0 δ)` with `δ` the full log-weight difference, preserves `π = exp ∘ lw`. -/
theorem full_step_invariant {n m : ℕ} (lw : Fin n → ℝ)
    (blocks : List (Fin n → Fin m))
    (moves : List ((Fin n → ℝ) × (Fin n → Fin n)))
    (hinv : ∀ mv ∈ moves, ∀ x, mv.2 (mv.2 x) = x)
    (hdiff : ∀ mv ∈ moves, ∀ x, mv.1 x = lw (mv.2 x) - lw x) :
    stepAll (blocks.map (fun g => heat (fun x => Real.exp (lw x)) g) ++
             moves.map (fun mv => kernelR (fun x => Real.exp (mv.1 x)) mv.2))
      (fun x => Real.exp (lw x)) = fun x => Real.exp (lw x) := by
  apply stepAll_invariant
  intro K hK
  rcases List.mem_append.mp hK with hK | hK
  · obtain ⟨g, -, rfl⟩ := List.mem_map.mp hK
    exact heat_invariant _ (fun x => Real.exp_pos _) g
  · obtain ⟨mv, hm, rfl⟩ := List.mem_map.mp hK
    refine kernelR_invariant (fun x => Real.exp (lw x)) (fun x => Real.exp (mv.1 x))
      (fun x => Real.exp_pos _) mv.2 (hinv mv hm) (fun x _ => ?_)
    rw [hdiff mv hm x, Real.exp_sub]

/-- The acceptance threshold the code evaluates, `exp (min 0 δ)`, is the acceptance `min 1 (exp δ)`
used by `kernelR`. -/
theorem code_threshold_is_acceptance (d : ℝ) : Real.exp (min 0 d) = min 1 (Real.exp d) :=
  exp_min_zero d

end GpuPort.Full

#print axioms GpuPort.Full.heat_invariant
#print axioms GpuPort.Full.kernelR_invariant
#print axioms GpuPort.Full.full_step_invariant
#print axioms GpuPort.Full.code_threshold_is_acceptance
