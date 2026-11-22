import WordEnergy.Boltzmann

/-!
# Pindaan 9, R1: claims B-L4a–c for the sense → cue mixture B

For one held-out prediction of model B with finite component set `Z`:
* `ρ z > 0`   prior weight of component `z` (need not be normalised here),
* `lik z > 0` likelihood of the observed cue set `X` under `z` (product of `p(c|w,z)`),
* `pred z`    probability of the held-out cue `y` under `z`.

Posterior `post z = ρ z * lik z / Σ ρ lik`; predictive `marg = Σ_z post z * pred z`;
loss `= -log marg`.

* **B-L4a** relabelling components (any permutation `σ`, applied to all parameters) leaves
  `marg` unchanged and permutes the posterior.
* **B-L4b** if every component has the same cue likelihood and the same prediction, the
  posterior equals the normalised prior and `marg` equals the single-component prediction.
* **B-L4c** (scalar form) if a loss `f a b` of two component parameters is symmetric, then at
  a symmetric point the derivatives with respect to the two components coincide: identical
  components receive identical gradients, so the symmetry is not broken by the gradient.
  This is stated for one real parameter per component and an arbitrary operator `D` (so it
  covers `deriv` without importing calculus); the vector case applies it to each directional
  derivative. It says nothing about Adam, clipping or floating point.

Lean checks these finite algebraic identities only, not the Python/JAX code.
-/

open Finset Real

namespace WordEnergy.SenseMixtureB

variable {Z : Type*} [Fintype Z]

noncomputable def evidence (ρ lik : Z → ℝ) : ℝ := ∑ z, ρ z * lik z

noncomputable def post (ρ lik : Z → ℝ) (z : Z) : ℝ := ρ z * lik z / evidence ρ lik

noncomputable def marg (ρ lik pred : Z → ℝ) : ℝ := ∑ z, post ρ lik z * pred z

/-- B-L4a (evidence): relabelling leaves the evidence unchanged. -/
theorem evidence_perm (σ : Equiv.Perm Z) (ρ lik : Z → ℝ) :
    evidence (ρ ∘ σ) (lik ∘ σ) = evidence ρ lik := by
  unfold evidence
  exact Equiv.sum_comp σ (fun z => ρ z * lik z)

/-- B-L4a (posterior): the relabelled posterior is the old posterior read through `σ`. -/
theorem post_perm (σ : Equiv.Perm Z) (ρ lik : Z → ℝ) (z : Z) :
    post (ρ ∘ σ) (lik ∘ σ) z = post ρ lik (σ z) := by
  unfold post
  rw [evidence_perm]
  rfl

/-- B-L4a (prediction, hence loss): relabelling leaves the predictive probability unchanged. -/
theorem marg_perm (σ : Equiv.Perm Z) (ρ lik pred : Z → ℝ) :
    marg (ρ ∘ σ) (lik ∘ σ) (pred ∘ σ) = marg ρ lik pred := by
  unfold marg
  simp_rw [post_perm]
  exact Equiv.sum_comp σ (fun z => post ρ lik z * pred z)

theorem loss_perm (σ : Equiv.Perm Z) (ρ lik pred : Z → ℝ) :
    -Real.log (marg (ρ ∘ σ) (lik ∘ σ) (pred ∘ σ)) = -Real.log (marg ρ lik pred) := by
  rw [marg_perm]

/-- B-L4b (posterior): identical likelihoods give posterior = normalised prior. -/
theorem post_const_lik (ρ : Z → ℝ) (L : ℝ) (hL : 0 < L) (hρ : 0 < ∑ z, ρ z) (z : Z) :
    post ρ (fun _ => L) z = ρ z / ∑ v, ρ v := by
  unfold post evidence
  rw [← Finset.sum_mul]
  field_simp

/-- B-L4b (prediction): identical components predict exactly like one component. -/
theorem marg_const (ρ : Z → ℝ) (L P : ℝ) (hL : 0 < L) (hρ : 0 < ∑ z, ρ z) :
    marg ρ (fun _ => L) (fun _ => P) = P := by
  unfold marg
  simp_rw [post_const_lik ρ L hL hρ, div_eq_mul_inv]
  rw [← Finset.sum_mul, ← Finset.sum_mul, mul_inv_cancel₀ hρ.ne', one_mul]

/-- B-L4c (scalar form): for a symmetric two-component loss, the section through the first
component at a symmetric point equals the section through the second, so ANY operator `D` on
functions `ℝ → ℝ` (derivative at `c`, a directional derivative, a finite difference) gives the
same value for both components: identical components get identical gradients. -/
theorem symmetric_partials (f : ℝ → ℝ → ℝ) (hsym : ∀ a b, f a b = f b a) (c : ℝ)
    (D : (ℝ → ℝ) → ℝ) : D (fun a => f a c) = D (fun b => f c b) := by
  have : (fun b => f c b) = (fun a => f a c) := funext (fun b => hsym c b)
  rw [this]

/-- Concrete instance: the central finite difference of the two sections is equal. -/
theorem symmetric_finite_difference (f : ℝ → ℝ → ℝ) (hsym : ∀ a b, f a b = f b a) (c h : ℝ) :
    (f (c + h) c - f (c - h) c) / (2 * h) = (f c (c + h) - f c (c - h)) / (2 * h) := by
  rw [hsym c (c + h), hsym c (c - h)]

/-- The two-component predictive probability is symmetric under swapping the components'
parameters, so B-L4c applies to the B loss for `Z = Fin 2`. -/
theorem marg_swap (ρ lik pred : Fin 2 → ℝ) :
    marg (ρ ∘ Equiv.swap 0 1) (lik ∘ Equiv.swap 0 1) (pred ∘ Equiv.swap 0 1) = marg ρ lik pred :=
  marg_perm (Equiv.swap 0 1) ρ lik pred

end WordEnergy.SenseMixtureB

#print axioms WordEnergy.SenseMixtureB.evidence_perm
#print axioms WordEnergy.SenseMixtureB.post_perm
#print axioms WordEnergy.SenseMixtureB.marg_perm
#print axioms WordEnergy.SenseMixtureB.loss_perm
#print axioms WordEnergy.SenseMixtureB.post_const_lik
#print axioms WordEnergy.SenseMixtureB.marg_const
#print axioms WordEnergy.SenseMixtureB.symmetric_partials
#print axioms WordEnergy.SenseMixtureB.marg_swap
#print axioms WordEnergy.SenseMixtureB.symmetric_finite_difference
