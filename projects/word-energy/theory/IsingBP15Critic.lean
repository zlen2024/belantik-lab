import WordEnergy.Boltzmann

/-!
# Critic, Pindaan 15 R4 (pseudoword teacher-transfer test for IB2-distill)

Source: `notes/SENSE_MECHANISM_GATE_PROTOCOL.md` §15.4; code `scripts/run_ising_b_r4.py::primary`, `::decide`
(lines 131–144); decision run `480712b031e54215bdc4f35ef5ac3bce`.

* **Q1 (`decide`, `observed_verdict`).** The frozen rule, transcribed from `decide` and `primary`
  (`pass = pooled ∧ seeds ≥ 2`, `any = pooled ∨ seeds ≥ 2`, `T2: lb > −.03`). With the logged gate values
  (G: pooled, 3 seeds; T1: pooled, 3 seeds; T2 lb = −.02517; M0: pooled, 3 seeds) it returns `transfer_not_specific`.
* **Q2 (`verdict_ignores_paired_specificity`).** The verdict is a function of `(G, T1, T2 lb, M0 vs null)` only; it is
  invariant under any change of the paired IB2d0 − M0 contrast and of the from-scratch baseline IB2s.
* **Q3 (`transfers_needs_m0_fail`, `specific_advantage_not_sufficient`, `transfer_with_m0_better`).** The verdict
  `ib_transfers_teacher_senses` implies only that M0 fails *against the null*. There are inputs where IB2d0 beats M0 with
  a paired LB > 0 and the verdict is still `transfer_not_specific`, and inputs where M0 has the larger mean AUC and the
  verdict is `ib_transfers_teacher_senses`. So T3 is a null test on the control, not a paired specificity test.
* **Q4 (`one_target_bound`, `one_target_exceeds_margin`).** With `n` targets and per-target AUC differences bounded by 1,
  changing one target moves the macro mean by at most `1/n`; for `n = 15`, `1/15 > .03` (the T2 margin).

Finite logic and real arithmetic only. Nothing about JAX, distillation, IB training, finite-sample AUC or hardware.
-/

namespace WordEnergy.IsingBP15Critic

inductive Verdict
  | teacher_not_valid
  | ib_transfers_teacher_senses
  | transfer_not_specific
  | ib_partial_transfer
  | ambiguous
  | ib_transfer_fails
  deriving DecidableEq, Repr

/-- `primary(X)`: pooled LB95(min-seed AUC − null) > 0, and the number of seeds above the seed null q97.5. -/
structure Primary where
  pooled : Bool
  seeds : ℕ

def Primary.pass (p : Primary) : Bool := p.pooled && decide (2 ≤ p.seeds)
def Primary.any (p : Primary) : Bool := p.pooled || decide (2 ≤ p.seeds)

/-- Transcription of `run_ising_b_r4.py::decide` (MARGIN = .03). -/
def decideR4 (G T1 : Primary) (t2lb : ℚ) (M0 : Primary) : Verdict :=
  if !G.pass then .teacher_not_valid
  else if T1.pass then
    (if -3/100 < t2lb then (if !M0.pass then .ib_transfers_teacher_senses else .transfer_not_specific)
     else .ib_partial_transfer)
  else if T1.any then .ambiguous else .ib_transfer_fails

/-- Everything the decision run measured that a reader might think is relevant. -/
structure R4Data where
  G : Primary
  T1 : Primary
  M0 : Primary
  IB2s : Primary
  t2lb : ℚ
  dM0_mean : ℚ   -- paired mean of IB2d0 − M0 (AUC_bal 50:50)
  dM0_lb : ℚ     -- paired LB95 of IB2d0 − M0
  dIB2s_mean : ℚ -- paired mean of IB2d0 − IB2s

def verdictOf (d : R4Data) : Verdict := decideR4 d.G d.T1 d.t2lb d.M0

/-- Q1: the logged gate values give `transfer_not_specific` (T2 lb = −.025170…, rounded to −2517/100000). -/
theorem observed_verdict :
    decideR4 ⟨true, 3⟩ ⟨true, 3⟩ (-2517/100000) ⟨true, 3⟩ = .transfer_not_specific := by
  norm_num [decideR4, Primary.pass]

/-- Q2: the paired IB2d0 − M0 contrast and the IB2s baseline never enter the verdict. -/
theorem verdict_ignores_paired_specificity (d : R4Data) (s : Primary) (a b c : ℚ) :
    verdictOf { d with IB2s := s, dM0_mean := a, dM0_lb := b, dIB2s_mean := c } = verdictOf d := rfl

/-- Q3a: `ib_transfers_teacher_senses` certifies only that M0 fails primary against the null. -/
theorem transfers_needs_m0_fail (d : R4Data) (h : verdictOf d = .ib_transfers_teacher_senses) :
    d.M0.pass = false := by
  unfold verdictOf decideR4 at h
  cases hM : d.M0.pass
  · rfl
  · exfalso; simp only [hM] at h; split_ifs at h; simp_all

/-- Q3b: a measured specific advantage (paired LB of IB2d0 − M0 > 0) does not rescue the verdict. -/
theorem specific_advantage_not_sufficient :
    ∃ d : R4Data, 0 < d.dM0_lb ∧ verdictOf d = .transfer_not_specific :=
  ⟨⟨⟨true, 3⟩, ⟨true, 3⟩, ⟨true, 3⟩, ⟨true, 3⟩, 0, 3/100, 1/100, 0⟩, by norm_num, by norm_num [verdictOf, decideR4, Primary.pass]⟩

/-- Q3c: the specific-transfer verdict is reachable even when M0 has the larger mean AUC (M0 just misses the null). -/
theorem transfer_with_m0_better :
    ∃ d : R4Data, d.dM0_mean < 0 ∧ verdictOf d = .ib_transfers_teacher_senses :=
  ⟨⟨⟨true, 3⟩, ⟨true, 2⟩, ⟨false, 3⟩, ⟨true, 3⟩, 0, -1/100, -3/100, 0⟩, by norm_num, by norm_num [verdictOf, decideR4, Primary.pass]⟩

/-- Q4: changing one of `n` targets (difference bounded by 1) moves the macro mean by at most `1/n`. -/
theorem one_target_bound {n : ℕ} (hn : 0 < n) (f g : Fin n → ℝ) (i : Fin n) (h : ∀ j, j ≠ i → f j = g j)
    (hb : |f i - g i| ≤ 1) :
    |(∑ j, f j) / n - (∑ j, g j) / n| ≤ 1 / n := by
  have hs : (∑ j, f j) - (∑ j, g j) = f i - g i := by
    rw [← Finset.sum_sub_distrib]
    rw [Finset.sum_eq_single i (fun j _ hj => by rw [h j hj, sub_self]) (fun hi => absurd (Finset.mem_univ i) hi)]
  have hnpos : (0 : ℝ) < n := by exact_mod_cast hn
  rw [← sub_div, hs, abs_div, abs_of_pos hnpos]
  exact div_le_div_of_nonneg_right hb hnpos.le

/-- Q4 numeric: for the 15 targets of `random:50:50`, one target can exceed the .03 margin. -/
theorem one_target_exceeds_margin : (3 : ℝ) / 100 < 1 / 15 := by norm_num

end WordEnergy.IsingBP15Critic
