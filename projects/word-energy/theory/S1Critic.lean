import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

/-!
# S1 critic (Pindaan 30): the frozen decision rule and the parameter-count comparison

Source: `notes/SENSE_MECHANISM_GATE_PROTOCOL.md` §S1.4 (freeze `e9bdca6`); code `scripts/run_s1.py::decide_rule`,
`word_energy/ising_selector_b.py::init_params`, `word_energy/sense_mixture_b.py::init_params` (ARMS_B).

Claims checked here (encoded claims only; not the bootstrap, the JAX code, or the AUC numbers themselves):
1. `verdict_indep_of_hi`: with valid fixture, enough targets and both models above null, if `-m < mean` and
   `lo < -m` (and `0 < m`), the rule returns `inconclusive` for EVERY upper bound `hi`. So whether the logged CI
   excludes 0 (hi = -0.0003) or not (a 10,000-resample hi = +0.0004) cannot change the S1 verdict.
2. `s1_instance`: the logged values mean = -0.0146, lo = -0.0292, m = 0.02 satisfy those hypotheses.
3. `b2_adv_needs_mean`: `b2_advantage` requires `mean ≤ -m`; "CI excludes 0" alone (hi < 0) is never enough.
4. Parameter counts (V = 2000 centers = 2000 cues): IB2 = 70,000, B2 = 132,000, B1w = 132,000; per-center
   parameters 13 (IB2: a 6, kappa 6, pi 1) vs 44 (B2: t 2×21, pi 2); per-cue parameters equal (22 = 22).
-/

namespace WordEnergy.S1Critic

inductive Verdict
  | invalid | notAboveNull | ibAdvantage | b2Advantage | equivalent | inconclusive
  deriving DecidableEq, Repr

/-- Mirror of `run_s1.decide_rule` after the validity / eligibility / primary gates have passed. -/
noncomputable def rule (m mean lo hi : ℝ) : Verdict :=
  if 0 < lo ∧ m ≤ mean then .ibAdvantage
  else if hi < 0 ∧ mean ≤ -m then .b2Advantage
  else if -m ≤ lo ∧ hi ≤ m then .equivalent
  else .inconclusive

theorem verdict_indep_of_hi (m mean lo hi : ℝ) (hm : 0 < m) (h1 : -m < mean) (h2 : lo < -m) :
    rule m mean lo hi = .inconclusive := by
  unfold rule
  have a : ¬ (0 < lo ∧ m ≤ mean) := fun h => by linarith [h.1]
  have b : ¬ (hi < 0 ∧ mean ≤ -m) := fun h => by linarith [h.2]
  have c : ¬ (-m ≤ lo ∧ hi ≤ m) := fun h => by linarith [h.1]
  simp [a, b, c]

theorem s1_instance (hi : ℝ) : rule 0.02 (-0.0146) (-0.0292) hi = .inconclusive :=
  verdict_indep_of_hi _ _ _ _ (by norm_num) (by norm_num) (by norm_num)

theorem b2_adv_needs_mean (m mean lo hi : ℝ) (h : rule m mean lo hi = .b2Advantage) : mean ≤ -m := by
  unfold rule at h
  split_ifs at h with h1 h2 h3
  exact h2.2

/-- Parameter counts as a function of the vocabulary sizes. -/
def ib2Params (nc nq : ℕ) : ℕ := nq * (6 + 15 + 1) + nc * (6 + 6 + 1)
def mixParams (nc nq K d : ℕ) : ℕ := nq * (d + 1) + nc * (K * d + K)

theorem ib2_count : ib2Params 2000 2000 = 70000 := by decide
theorem b2_count : mixParams 2000 2000 2 21 = 132000 := by decide
theorem b1w_count : mixParams 2000 2000 1 32 = 132000 := by decide
theorem per_cue_equal : (6 + 15 + 1 : ℕ) = 21 + 1 := by decide
theorem per_center_ratio : (6 + 6 + 1 : ℕ) * 44 = 13 * (2 * 21 + 2) := by decide

end WordEnergy.S1Critic

#print axioms WordEnergy.S1Critic.verdict_indep_of_hi
#print axioms WordEnergy.S1Critic.s1_instance
#print axioms WordEnergy.S1Critic.b2_adv_needs_mean
#print axioms WordEnergy.S1Critic.ib2_count
#print axioms WordEnergy.S1Critic.b2_count
#print axioms WordEnergy.S1Critic.b1w_count
