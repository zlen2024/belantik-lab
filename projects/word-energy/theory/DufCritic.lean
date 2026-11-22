import WordEnergy.Boltzmann

/-!
# duf critic: per-center prior invariance and coarse-graining of TV (notes/DUF_CRITIC.md)

Code mapping (word_energy/sense_gate_training.py, scripts/evaluate_pseudoword_models.py):
* state logits for center `w` and context `x`: `L x s = lq_w(s) + Σ_c log m_c(s)` (64 states `s`);
* center posterior `p(s | w, x) = softmax (L x) s` (`center_posterior`, evaluator `posterior`);
* center score `score(w | x) = prior_w + log Σ_s exp (L x s)` (`center_scores`), with
  `prior_w = α log(pool_count_w + 1)`, a constant per center that does not depend on `x`.

**D1.** Adding any constant `c` to every state logit leaves the softmax unchanged.
**D2.** `c + log Σ exp L = log Σ exp (c + L)`: the prior is equivalently a per-center constant on
every state logit of that center.
**D3.** Hence the L1 (= 2·TV) distance between the posteriors of two contexts for the same center is
invariant to the prior, for any constants `c₁, c₂`. A per-center, context-independent prior cannot by
itself create (or remove) between-context posterior variation; α can act only through the learned
parameters `lq`, `m_c` (training dynamics), which is not covered here.
**D4.** Coarse-graining (any map `f` from 64 states to fewer classes, e.g. a 2-way readout) cannot
increase the L1 distance. This does NOT imply anything about AUC, which is rank-based.
-/

open Finset Real

namespace WordEnergy.DufCritic

variable {S : Type*} [Fintype S]

/-- Softmax over a finite state set. -/
noncomputable def softmax (L : S → ℝ) (s : S) : ℝ := exp (L s) / ∑ t, exp (L t)

/-- **D1.** Softmax is invariant to adding a constant to every logit. -/
theorem softmax_add_const (c : ℝ) (L : S → ℝ) : softmax (fun s => c + L s) = softmax L := by
  funext s
  unfold softmax
  simp_rw [exp_add]
  rw [← Finset.mul_sum]
  rcases (Finset.univ : Finset S).eq_empty_or_nonempty with h | h
  · have : (∑ t, exp (L t)) = 0 := by rw [h, Finset.sum_empty]
    rw [this]; simp
  · have hpos : 0 < ∑ t, exp (L t) := Finset.sum_pos (fun t _ => exp_pos (L t)) h
    field_simp

/-- **D2.** The center prior outside the log-sum-exp equals a constant on every state logit. -/
theorem center_score_shift [Nonempty S] (c : ℝ) (L : S → ℝ) :
    c + log (∑ s, exp (L s)) = log (∑ s, exp (c + L s)) := by
  have hpos : 0 < ∑ s, exp (L s) := Finset.sum_pos (fun t _ => exp_pos (L t)) Finset.univ_nonempty
  simp_rw [exp_add]
  rw [← Finset.mul_sum, log_mul (exp_pos c).ne' hpos.ne', log_exp]

/-- **D3.** Between-context L1 distance of the center posterior is invariant to per-center constants. -/
theorem posterior_l1_invariant (c₁ c₂ : ℝ) (L₁ L₂ : S → ℝ) :
    ∑ s, |softmax (fun t => c₁ + L₁ t) s - softmax (fun t => c₂ + L₂ t) s|
      = ∑ s, |softmax L₁ s - softmax L₂ s| := by
  rw [softmax_add_const, softmax_add_const]

/-- **D4.** Coarse-graining contracts the L1 distance (data processing for TV). -/
theorem coarse_grain_l1_le {B : Type*} [Fintype B] [DecidableEq B] (f : S → B) (p q : S → ℝ) :
    ∑ b, |∑ s ∈ univ.filter (fun s => f s = b), (p s - q s)| ≤ ∑ s, |p s - q s| := by
  calc ∑ b, |∑ s ∈ univ.filter (fun s => f s = b), (p s - q s)|
      ≤ ∑ b, ∑ s ∈ univ.filter (fun s => f s = b), |p s - q s| :=
        Finset.sum_le_sum (fun b _ => Finset.abs_sum_le_sum_abs _ _)
    _ = ∑ s, |p s - q s| := Finset.sum_fiberwise univ f (fun s => |p s - q s|)

/-- Non-vacuity: D1 on two states with distinct logits (the softmax is not constant). -/
example : softmax (fun s : Fin 2 => (3 : ℝ) + (if s = 0 then 1 else 0)) =
    softmax (fun s : Fin 2 => if s = 0 then (1 : ℝ) else 0) :=
  softmax_add_const 3 _

/-- Non-vacuity: D4 can be strict. Two point masses collapsed into one class have coarse L1 = 0,
while their fine L1 is 2. -/
example : (∑ b : Fin 1, |∑ s ∈ (univ : Finset (Fin 2)).filter (fun _ => (0 : Fin 1) = b),
      ((if s = 0 then (1 : ℝ) else 0) - (if s = 1 then 1 else 0))|) = 0 := by
  simp

example : (∑ s : Fin 2, |(if s = 0 then (1 : ℝ) else 0) - (if s = 1 then 1 else 0)|) = 2 := by
  simp [Fin.sum_univ_two]; norm_num

end WordEnergy.DufCritic

#print axioms WordEnergy.DufCritic.softmax_add_const
#print axioms WordEnergy.DufCritic.center_score_shift
#print axioms WordEnergy.DufCritic.posterior_l1_invariant
#print axioms WordEnergy.DufCritic.coarse_grain_l1_le
