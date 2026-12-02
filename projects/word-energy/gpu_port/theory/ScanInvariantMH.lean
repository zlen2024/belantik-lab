import Mathlib.Analysis.SpecialFunctions.Log.Deriv

/-!
# GPU port: one scan step (Gibbs, then CF and swap Metropolis kernels) preserves the target

Critic round 8 (Opus 5.5). This connects `KernelComposition.lean` (conditional composition),
`MetropolisKernel.lean` (Metropolis with an involutive proposal is invariant) and the residual
lemmas (`CFResidual.lean`, `SwapAndPadding.lean`): the code accepts with
`u < exp (min 0 δ)` where `δ` is a LOGICAL log-weight difference. If that `δ` equals the full
log-weight difference `lw (f x) - lw x` (what the residual lemmas give), the kernel the code
describes is exactly the Metropolis kernel for `π = exp ∘ lw`, so every CF and swap kernel
preserves `π`; composing any list of them after a `π`-invariant Gibbs kernel preserves `π`.

Lean files in `gpu_port/theory/` are not a Lake library, so the Metropolis kernel lemmas of
`MetropolisKernel.lean` are restated here (same statements, re-proved) rather than imported.

Premises still NOT proved: the Gibbs sweep's invariance (`hG`, a THRML library kernel), that the
Python/JAX/CUDA code implements these kernels (only checked by bitwise comparison on tested
cases), that `δ` computed in floating point equals the real `δ`, mixing, and model performance.
-/

namespace GpuPort.Scan
open Finset

def step {n : ℕ} (K : Fin n → Fin n → ℝ) (μ : Fin n → ℝ) : Fin n → ℝ := fun j => ∑ i, μ i * K i j

/-- Apply the kernels of a list in order. -/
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

theorem mh_flow (a b : ℝ) (ha : 0 < a) (hb : 0 < b) : a * min 1 (b / a) = b * min 1 (a / b) := by
  rcases le_total a b with h | h
  · rw [min_eq_left ((one_le_div ha).mpr h), min_eq_right ((div_le_one hb).mpr h)]
    field_simp
  · rw [min_eq_right ((div_le_one ha).mpr h), min_eq_left ((one_le_div hb).mpr h)]
    field_simp

/-- The kernel as the code describes it: propose `f i`, accept with `min 1 (ρ i)`. -/
noncomputable def accR {n : ℕ} (ρ : Fin n → ℝ) (f : Fin n → Fin n) (i : Fin n) : ℝ :=
  if f i = i then 0 else min 1 (ρ i)

noncomputable def kernelR {n : ℕ} (ρ : Fin n → ℝ) (f : Fin n → Fin n) (i j : Fin n) : ℝ :=
  (if j = f i ∧ f i ≠ i then accR ρ f i else 0) + (if j = i then 1 - accR ρ f i else 0)

theorem kernelR_row_sum {n : ℕ} (ρ : Fin n → ℝ) (f : Fin n → Fin n) (i : Fin n) :
    ∑ j, kernelR ρ f i j = 1 := by
  unfold kernelR
  rw [Finset.sum_add_distrib]
  by_cases h : f i = i
  · simp [h, accR]
  · have e : ∀ j : Fin n, (if j = f i ∧ f i ≠ i then accR ρ f i else 0)
        = (if j = f i then accR ρ f i else 0) := by
      intro j; simp [h]
    simp only [e, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
    ring

theorem kernelR_detailed_balance {n : ℕ} (π ρ : Fin n → ℝ) (hπ : ∀ x, 0 < π x)
    (f : Fin n → Fin n) (hf : ∀ x, f (f x) = x) (hρ : ∀ x, f x ≠ x → ρ x = π (f x) / π x)
    (i j : Fin n) : π i * kernelR ρ f i j = π j * kernelR ρ f j i := by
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

/-- Metropolis with an involutive proposal and the correct ratio preserves `π`. -/
theorem kernelR_invariant {n : ℕ} (π ρ : Fin n → ℝ) (hπ : ∀ x, 0 < π x)
    (f : Fin n → Fin n) (hf : ∀ x, f (f x) = x) (hρ : ∀ x, f x ≠ x → ρ x = π (f x) / π x) :
    step (kernelR ρ f) π = π :=
  invariant_of_detailed_balance _ _ (kernelR_row_sum ρ f)
    (kernelR_detailed_balance π ρ hπ f hf hρ)

/-- `exp (min 0 δ) = min 1 (exp δ)`: the code's threshold is the Metropolis acceptance. -/
theorem exp_min_zero (d : ℝ) : Real.exp (min 0 d) = min 1 (Real.exp d) := by
  rcases le_total 0 d with h | h
  · rw [min_eq_left h, Real.exp_zero, min_eq_left (Real.one_le_exp h)]
  · rw [min_eq_right h, min_eq_right (Real.exp_le_one_iff.mpr h)]

/-- If the code's (logical) difference `d` equals the full log-weight difference, then
`exp d` is the Metropolis ratio for `π = exp ∘ lw`. -/
theorem ratio_of_logdiff {n : ℕ} (lw d : Fin n → ℝ) (f : Fin n → Fin n)
    (hd : ∀ x, d x = lw (f x) - lw x) (x : Fin n) :
    Real.exp (d x) = Real.exp (lw (f x)) / Real.exp (lw x) := by
  rw [hd, Real.exp_sub]

/-- One scan step: a `π`-invariant Gibbs kernel, then any list of Metropolis kernels with
involutive proposals whose acceptance uses a difference equal to the full log-weight
difference (CF flips and replica swaps), preserves `π = exp ∘ lw`. -/
theorem scan_step_invariant {n : ℕ} (lw : Fin n → ℝ) (G : Fin n → Fin n → ℝ)
    (hG : step G (fun x => Real.exp (lw x)) = fun x => Real.exp (lw x))
    (moves : List ((Fin n → ℝ) × (Fin n → Fin n)))
    (hinv : ∀ m ∈ moves, ∀ x, m.2 (m.2 x) = x)
    (hdiff : ∀ m ∈ moves, ∀ x, m.1 x = lw (m.2 x) - lw x) :
    stepAll (moves.map (fun m => kernelR (fun x => Real.exp (m.1 x)) m.2))
        (step G (fun x => Real.exp (lw x))) = fun x => Real.exp (lw x) := by
  rw [hG]
  apply stepAll_invariant
  intro K hK
  obtain ⟨m, hm, rfl⟩ := List.mem_map.mp hK
  exact kernelR_invariant (fun x => Real.exp (lw x)) (fun x => Real.exp (m.1 x))
    (fun x => Real.exp_pos _) m.2 (hinv m hm)
    (fun x _ => ratio_of_logdiff lw m.1 m.2 (hdiff m hm) x)

end GpuPort.Scan

#print axioms GpuPort.Scan.stepAll_invariant
#print axioms GpuPort.Scan.kernelR_invariant
#print axioms GpuPort.Scan.exp_min_zero
#print axioms GpuPort.Scan.scan_step_invariant
