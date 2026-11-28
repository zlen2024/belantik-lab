import WordEnergy.Boltzmann

/-!
# Critic, Pindaan 13 R3 (teacher-dependence curve): why chance teachers make the frozen rule a student-only test

Source: `notes/SENSE_MECHANISM_GATE_PROTOCOL.md` §13.2–13.5; code `scripts/run_ising_b_teacher_curve.py::decide`,
`word_energy/sense_mixture_b.py::init_params` (`t_{w,1} = t_{w,0} + .01 ε`).

* **Q1 `equivariant_fix_iterate`.** If an update map `step` commutes with a swap `σ` (`step ∘ σ = σ ∘ step`) and `x` is
  swap-fixed, then every iterate `step^[n] x` is swap-fixed. Interpretation (assumption, not proved here): the B2 loss is
  invariant under swapping the two components (`t`, `π` columns), and one Adam/clip step on a fixed batch is
  permutation-equivariant, so an init with `t_1 = t_0` exactly would never split. The `.01 ε` offset is the ONLY
  symmetry-breaking term; the split at small `U` is that seed perturbation grown by instability, not a weak version of the
  converged sense split.
* **Q2 `chance_teacher_rule`.** If every weak-teacher point has `A_T = c`, then the frozen mean condition
  `∑ (A_S − A_T) ≥ m · n` is equivalent to `∑ A_S ≥ (c + m) · n`, and `A_S − A_T > 0 ↔ A_S > c` pointwise. With
  `c = 1/2`, `m = .03`, the rule `ib_adds_beyond_teacher` reduces to "the student alone has macro AUC ≥ .53 and is above
  chance in ≥ 2/3 points": a statement with no teacher term left in it.

Finite real identities and an abstract iteration lemma only. Nothing about JAX, Adam's actual equivariance, finite data, AUC
estimation or the empirical size of the student's own ability.
-/

namespace WordEnergy.IsingBP13Critic

/-- Q1: equivariance preserves the swap-fixed set under iteration. -/
theorem equivariant_fix_iterate {X : Type*} (σ step : X → X) (h : ∀ y, step (σ y) = σ (step y))
    (x : X) (hx : σ x = x) : ∀ n : ℕ, σ (step^[n] x) = step^[n] x := by
  intro n
  induction n with
  | zero => simpa using hx
  | succ n ih =>
    rw [Function.iterate_succ_apply', ← h, ih]

/-- Q2a: with all teacher values equal to `c`, the frozen mean-Δ condition involves only the student. -/
theorem chance_teacher_rule {ι : Type*} (S : Finset ι) (s t : ι → ℝ) (c m : ℝ) (ht : ∀ i ∈ S, t i = c) :
    (∑ i ∈ S, (s i - t i)) ≥ m * S.card ↔ (∑ i ∈ S, s i) ≥ (c + m) * S.card := by
  have h1 : (∑ i ∈ S, (s i - t i)) = (∑ i ∈ S, s i) - c * S.card := by
    rw [Finset.sum_sub_distrib, Finset.sum_congr rfl ht, Finset.sum_const, nsmul_eq_mul]; ring
  rw [h1]; constructor <;> intro h <;> nlinarith

/-- Q2b: pointwise sign condition. -/
theorem chance_teacher_sign (a c : ℝ) : a - c > 0 ↔ a > c := sub_pos

/-- Non-vacuity: a 3-point example with chance teacher and student values .60, .52, .58 meets the mean condition (m = .03). -/
example : ((0.60 : ℝ) - 1/2) + ((0.52 : ℝ) - 1/2) + ((0.58 : ℝ) - 1/2) ≥ (0.03 : ℝ) * 3 := by norm_num

end WordEnergy.IsingBP13Critic
