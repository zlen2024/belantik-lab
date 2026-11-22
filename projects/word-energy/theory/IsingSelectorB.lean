import WordEnergy.Boltzmann

/-!
# Pindaan 10, R1: Ising selector B (IB) claims IB-L1 – IB-L3

Selector spin states form a finite type `H` (for IB, `H = Fin 2` encoding `h = ±1`); leaf spin
states form a finite type `U` (for Ising6, 64 states); a window has `k` clamped cues `j : Fin k`.

* `ρ h > 0` selector prior weight; `p j h > 0` emission probability of cue `j` under `h`;
* the mixture (classical B) posterior is `r h = ρ h * Π_j p j h / Σ_h' ρ h' * Π_j p j h'`.

**IB-L2 (THRML mapping).** If each emission is a leaf-state sum
`p j h = C j * (Σ_u g j h u) / Z h` (cue-code Boltzmann weight `g j h u ≥ 0`, cue constant
`C j`, partition `Z h ≠ 0` over the cue vocabulary), then the joint star weight over the selector
and all `k` leaf blocks, `J h u = ρ h * Π_j (C j * g j h (u j) / Z h)`, has selector marginal
`Σ_u J h u = ρ h * Π_j p j h`. Hence the selector marginal of the Ising star equals the mixture
posterior after normalisation. (Product–sum exchange over `Fin k → U`.)

**IB-L1 (spin flip).** Relabelling the selector by an involution / permutation `σ` of `H`,
applied to prior and emissions, leaves the evidence unchanged and permutes the posterior.

**IB-L3 (κ = 0).** If emissions do not depend on `h`, the posterior equals the normalised prior.

Lean checks these finite identities only; not JAX, Adam, sampling error or data.
-/

open Finset

namespace WordEnergy.IsingSelectorB

variable {H U : Type*} [Fintype H] [Fintype U]

noncomputable def unnorm {k : ℕ} (ρ : H → ℝ) (p : Fin k → H → ℝ) (h : H) : ℝ := ρ h * ∏ j, p j h

noncomputable def post {k : ℕ} (ρ : H → ℝ) (p : Fin k → H → ℝ) (h : H) : ℝ :=
  unnorm ρ p h / ∑ h', unnorm ρ p h'

omit [Fintype H] in
/-- **IB-L2 (core).** Selector marginal of the Ising star weight equals the unnormalised mixture
posterior. -/
theorem star_marginal {k : ℕ} (ρ : H → ℝ) (C : Fin k → ℝ) (Z : H → ℝ) (g : Fin k → H → U → ℝ) (h : H) :
    ∑ u : Fin k → U, ρ h * ∏ j, (C j * g j h (u j) / Z h) =
      unnorm ρ (fun j h' => C j * (∑ v, g j h' v) / Z h') h := by
  unfold unnorm
  rw [← Finset.mul_sum]
  congr 1
  rw [← Fintype.prod_sum (fun j v => C j * g j h v / Z h)]
  refine Finset.prod_congr rfl (fun j _ => ?_)
  show _ = (C j * ∑ v, g j h v) / Z h
  rw [Finset.mul_sum]
  simp only [div_eq_mul_inv]
  rw [Finset.sum_mul]

/-- **IB-L2 (normalised).** Hence the normalised selector marginal is the mixture posterior. -/
theorem star_posterior {k : ℕ} (ρ : H → ℝ) (C : Fin k → ℝ) (Z : H → ℝ) (g : Fin k → H → U → ℝ) (h : H) :
    (∑ u : Fin k → U, ρ h * ∏ j, (C j * g j h (u j) / Z h)) /
      (∑ h', ∑ u : Fin k → U, ρ h' * ∏ j, (C j * g j h' (u j) / Z h')) =
      post ρ (fun j h' => C j * (∑ v, g j h' v) / Z h') h := by
  unfold post
  simp_rw [star_marginal]

/-- **IB-L1 (evidence).** Relabelling the selector leaves the evidence unchanged. -/
theorem evidence_perm {k : ℕ} (σ : Equiv.Perm H) (ρ : H → ℝ) (p : Fin k → H → ℝ) :
    ∑ h, unnorm (ρ ∘ σ) (fun j => p j ∘ σ) h = ∑ h, unnorm ρ p h := by
  unfold unnorm
  exact Equiv.sum_comp σ (fun h => ρ h * ∏ j, p j h)

/-- **IB-L1 (posterior).** The relabelled posterior is the old posterior read through `σ`. -/
theorem post_perm {k : ℕ} (σ : Equiv.Perm H) (ρ : H → ℝ) (p : Fin k → H → ℝ) (h : H) :
    post (ρ ∘ σ) (fun j => p j ∘ σ) h = post ρ p (σ h) := by
  unfold post
  rw [evidence_perm]
  rfl

/-- **IB-L3 (κ = 0).** Selector-independent emissions give posterior = normalised prior. -/
theorem post_flat {k : ℕ} (ρ : H → ℝ) (q : Fin k → ℝ) (hq : ∀ j, 0 < q j) (hρ : 0 < ∑ h, ρ h) (h : H) :
    post ρ (fun j _ => q j) h = ρ h / ∑ h', ρ h' := by
  unfold post unnorm
  have hQ : 0 < ∏ j, q j := Finset.prod_pos (fun j _ => hq j)
  rw [← Finset.sum_mul]
  field_simp

end WordEnergy.IsingSelectorB

#print axioms WordEnergy.IsingSelectorB.star_marginal
#print axioms WordEnergy.IsingSelectorB.star_posterior
#print axioms WordEnergy.IsingSelectorB.evidence_perm
#print axioms WordEnergy.IsingSelectorB.post_perm
#print axioms WordEnergy.IsingSelectorB.post_flat
