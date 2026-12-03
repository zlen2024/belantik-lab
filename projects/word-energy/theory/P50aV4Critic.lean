import Mathlib.Data.Fintype.BigOperators
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.Field.Basic
import Mathlib.Data.Rat.Defs
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity

/-!
# Critic of draft Pindaan 50a v4 (G4-0 repair, NOT frozen)

Source: `notes/PINDAAN_50A_DRAF_V4.md` (HEAD 55d40be) §1 (conditional L2 claim, oracle release r < r_lo),
§2 (exact DP certificate, sup over r), §5–§6 (retry cap, m = 48·3·T_max·(1+cap)).
Report: `notes/OPUS_PINDAAN_50A_V4_CRITIC.md`.

Model. As in `P50aV3Critic.lean`: finite `Ω`, non-negative rational weights, `prob w E = Σ_{ω∈E} w ω`.
`Real`, measure theory and binomial/normal tails are not used (not built in the pinned `theory/` env).

Proved here:
* `reject_K_only_bound`   : if the decision is "K in a fixed set R and tested", and an oracle-exempt
                            posterior is never tested, then P(reject) ≤ P(K ∈ R), and = 0 when exempt.
* `exempt_union_bound`    : m tests; exempt ones (decided before the readings) have empty rejection
                            events, the others have P ≤ u ⇒ P(any rejection) ≤ m·u.
* `trans_mono_state`, `trans_mono_r` : the two-state chain's transition probabilities
                            p01 = r(1-ρ), p11 = r + ρ(1-r) satisfy p01 ≤ p11 (ρ ≥ 0) and are
                            nondecreasing in r (0 ≤ ρ ≤ 1).
* `path_mono`, `count_mono_in_r` : monotone coupling. Driving both chains with the SAME uniforms,
                            the chain at r ≤ r' is pointwise ≤ the chain at r', so the count of ones
                            is ≤ as well. (This is the pathwise fact behind "K is stochastically increasing
                            in r for fixed ρ ≥ 0"; the step from pathwise order to the probability statement
                            is a standard coupling argument and is not formalised here.)
* `interval_bound`        : if every rejected K satisfies K ≤ L or K ≥ H, then
                            P(reject) ≤ P(K ≤ L) + P(K ≥ H). With the coupling this gives the interval
                            certificate U(r) ≤ P_a(K ≤ L) + P_b(K ≥ H) for r in [a, b].
* arithmetic of §5/§6 and of the DP numbers in the report (DP values are Python outputs, taken as given).

Not proved: any DP value, any tail probability, the two-state Markov null, monotonicity of the
reject thresholds of the minlike binomial test in r, monotonicity in ρ, the Python/JAX code, or any G4 result.
-/

namespace WordEnergy.P50aV4Critic

open Finset
open Classical

variable {Ω : Type*} [Fintype Ω]

noncomputable def prob (w : Ω → ℚ) (E : Set Ω) : ℚ := ∑ ω, if ω ∈ E then w ω else 0

lemma prob_mono (w : Ω → ℚ) (hw : ∀ ω, 0 ≤ w ω) {E F : Set Ω} (h : E ⊆ F) : prob w E ≤ prob w F := by
  unfold prob
  refine Finset.sum_le_sum (fun ω _ => ?_)
  by_cases hE : ω ∈ E
  · simp [hE, h hE]
  · by_cases hF : ω ∈ F <;> simp [hE, hF, hw ω]

lemma prob_empty (w : Ω → ℚ) : prob w (∅ : Set Ω) = 0 := by simp [prob]

lemma prob_union_le (w : Ω → ℚ) (hw : ∀ ω, 0 ≤ w ω) (E F : Set Ω) :
    prob w (E ∪ F) ≤ prob w E + prob w F := by
  unfold prob
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_le_sum (fun ω _ => ?_)
  by_cases hE : ω ∈ E <;> by_cases hF : ω ∈ F <;> simp [hE, hF, hw ω]

/-! ## 1. Rejection depends on K only; oracle exemption -/

/-- `K ω` = number of ones; `R` = rejection region in K (degenerate, minority ≥ 5, normal z, binomial k);
`T ω` = "tested" (τ̂ ≤ 4 and not unresolved); `exempt` = min(r,1-r) < r_lo, fixed by the oracle before
any reading. Exempt posteriors are never tested. Then P(reject) ≤ P(K ∈ R), and P(reject) = 0 if exempt. -/
theorem reject_K_only_bound (w : Ω → ℚ) (hw : ∀ ω, 0 ≤ w ω) (K : Ω → ℕ) (R : Set ℕ) (T : Ω → Prop)
    (exempt : Prop) (hex : exempt → ∀ ω, ¬ T ω) :
    prob w {ω | K ω ∈ R ∧ T ω} ≤ prob w {ω | K ω ∈ R} ∧
    (exempt → prob w {ω | K ω ∈ R ∧ T ω} = 0) := by
  refine ⟨prob_mono w hw (fun ω h => h.1), fun he => ?_⟩
  have : {ω | K ω ∈ R ∧ T ω} = (∅ : Set Ω) := by
    ext ω; simp only [Set.mem_setOf_eq, Set.mem_empty_iff_false, iff_false, not_and]
    exact fun _ => hex he ω
  rw [this, prob_empty]

theorem union_bound (w : Ω → ℚ) (hw : ∀ ω, 0 ≤ w ω) {m : ℕ} (E : Fin m → Set Ω) (u : ℚ)
    (h : ∀ i, prob w (E i) ≤ u) : prob w (⋃ i, E i) ≤ m * u := by
  have hpt : ∀ ω, (if ω ∈ ⋃ i, E i then w ω else 0) ≤ ∑ i, (if ω ∈ E i then w ω else 0) := by
    intro ω
    by_cases hU : ω ∈ ⋃ i, E i
    · obtain ⟨i, hi⟩ := Set.mem_iUnion.1 hU
      rw [if_pos hU]
      have hle := Finset.single_le_sum (f := fun j => if ω ∈ E j then w ω else 0)
        (fun j _ => by by_cases hj : ω ∈ E j <;> simp [hj, hw ω]) (Finset.mem_univ i)
      simpa [hi] using hle
    · rw [if_neg hU]
      exact Finset.sum_nonneg (fun j _ => by by_cases hj : ω ∈ E j <;> simp [hj, hw ω])
  calc prob w (⋃ i, E i) ≤ ∑ ω, ∑ i, (if ω ∈ E i then w ω else 0) :=
        Finset.sum_le_sum (fun ω _ => hpt ω)
    _ = ∑ i, prob w (E i) := by rw [Finset.sum_comm]; rfl
    _ ≤ ∑ _i : Fin m, u := Finset.sum_le_sum (fun i _ => h i)
    _ = m * u := by simp [Finset.sum_const, nsmul_eq_mul]

/-- Exempt tests (empty rejection event) still count in m, so the bound stays m·u (never smaller m). -/
theorem exempt_union_bound (w : Ω → ℚ) (hw : ∀ ω, 0 ≤ w ω) {m : ℕ} (ex : Fin m → Prop)
    (E : Fin m → Set Ω) (u : ℚ) (hu : 0 ≤ u) (hex : ∀ i, ex i → E i = ∅)
    (hin : ∀ i, ¬ ex i → prob w (E i) ≤ u) : prob w (⋃ i, E i) ≤ m * u := by
  refine union_bound w hw E u (fun i => ?_)
  by_cases h : ex i
  · rw [hex i h, prob_empty]; exact hu
  · exact hin i h

/-! ## 2. Monotone coupling of the two-state chain in r -/

/-- Transition probability to state 1 from state `b`: p11 if b, p01 otherwise. -/
def trans (r ρ : ℚ) : Bool → ℚ
  | true => r + ρ * (1 - r)
  | false => r * (1 - ρ)

theorem trans_mono_state (r ρ : ℚ) (hρ : 0 ≤ ρ) : trans r ρ false ≤ trans r ρ true := by
  show r * (1 - ρ) ≤ r + ρ * (1 - r); nlinarith

theorem trans_mono_r (r r' ρ : ℚ) (hρ1 : ρ ≤ 1) (hr : r ≤ r') (b : Bool) :
    trans r ρ b ≤ trans r' ρ b := by
  cases b
  · show r * (1 - ρ) ≤ r' * (1 - ρ); nlinarith
  · show r + ρ * (1 - r) ≤ r' + ρ * (1 - r'); nlinarith

/-- One step driven by a uniform `u`: next state = 1 iff u < p(current). -/
def step (p : Bool → ℚ) (u : ℚ) (x : Bool) : Bool := decide (u < p x)

/-- Path from initial state `decide (u 0 < r)` (stationary start with marginal r). -/
def path (p : Bool → ℚ) (r : ℚ) (u : ℕ → ℚ) : ℕ → Bool
  | 0 => decide (u 0 < r)
  | t + 1 => step p (u (t + 1)) (path p r u t)

lemma bool_le_of_imp {a b : Bool} (h : a = true → b = true) : a ≤ b := by
  cases a <;> cases b <;> simp_all

lemma step_mono (p q : Bool → ℚ) (hpq : ∀ b, p b ≤ q b) (hq : q false ≤ q true) (u : ℚ)
    (x y : Bool) (hxy : x ≤ y) : step p u x ≤ step q u y := by
  have hxy' : p x ≤ q y := by
    cases x <;> cases y
    · exact hpq false
    · exact le_trans (hpq false) hq
    · exact absurd hxy (by decide)
    · exact hpq true
  apply bool_le_of_imp
  intro h
  simp only [step, decide_eq_true_eq] at h ⊢
  exact lt_of_lt_of_le h hxy'

theorem path_mono (r r' ρ : ℚ) (hρ0 : 0 ≤ ρ) (hρ1 : ρ ≤ 1) (hr : r ≤ r') (u : ℕ → ℚ) :
    ∀ t, path (trans r ρ) r u t ≤ path (trans r' ρ) r' u t := by
  intro t
  induction t with
  | zero =>
    apply bool_le_of_imp
    intro h
    simp only [path, decide_eq_true_eq] at h ⊢
    exact lt_of_lt_of_le h hr
  | succ t ih =>
    exact step_mono _ _ (trans_mono_r r r' ρ hρ1 hr) (trans_mono_state r' ρ hρ0) _ _ _ ih

lemma ind_mono : ∀ a b : Bool, a ≤ b → (if a then 1 else 0 : ℕ) ≤ (if b then 1 else 0) := by decide

/-- Number of ones in the first n readings of one chain. -/
def count (p : Bool → ℚ) (r : ℚ) (u : ℕ → ℚ) (n : ℕ) : ℕ :=
  ∑ t ∈ Finset.range n, if path p r u t then 1 else 0

theorem count_mono_in_r (r r' ρ : ℚ) (hρ0 : 0 ≤ ρ) (hρ1 : ρ ≤ 1) (hr : r ≤ r') (u : ℕ → ℚ) (n : ℕ) :
    count (trans r ρ) r u n ≤ count (trans r' ρ) r' u n := by
  unfold count
  refine Finset.sum_le_sum (fun t _ => ?_)
  have h := path_mono r r' ρ hρ0 hρ1 hr u t
  exact ind_mono _ _ h

/-! ## 3. Interval certificate -/

/-- If every rejected K lies in {K ≤ L} ∪ {K ≥ H}, then P(reject ∧ tested) ≤ P(K ≤ L) + P(K ≥ H). -/
theorem interval_bound (w : Ω → ℚ) (hw : ∀ ω, 0 ≤ w ω) (K : Ω → ℕ) (R : Set ℕ) (T : Ω → Prop) (L H : ℕ)
    (hR : ∀ k ∈ R, k ≤ L ∨ H ≤ k) (A B : ℚ)
    (hA : prob w {ω | K ω ≤ L} ≤ A) (hB : prob w {ω | H ≤ K ω} ≤ B) :
    prob w {ω | K ω ∈ R ∧ T ω} ≤ A + B := by
  have hsub : {ω | K ω ∈ R ∧ T ω} ⊆ {ω | K ω ≤ L} ∪ {ω | H ≤ K ω} := by
    intro ω h; rcases hR _ h.1 with h1 | h1
    · exact Or.inl h1
    · exact Or.inr h1
  calc prob w {ω | K ω ∈ R ∧ T ω} ≤ prob w ({ω | K ω ≤ L} ∪ {ω | H ≤ K ω}) := prob_mono w hw hsub
    _ ≤ prob w {ω | K ω ≤ L} + prob w {ω | H ≤ K ω} := prob_union_le w hw _ _
    _ ≤ A + B := add_le_add hA hB

/-! ## 4. Arithmetic (DP values from the report, Python float64, taken as given) -/

/-- m with one retry per step: 48 · 3 · 300 · (1 + 1). -/
theorem family_size_cap1 : 48 * 3 * 300 * (1 + 1) = 86400 := by norm_num

theorem u_eff_value : ((1 : ℚ) / 100) / 86400 = 1 / 8640000 := by norm_num

/-- DP interval sup at ρ = .4 over r ∈ [3e-4, .5] (Modal CPU run, float64): 7.058e-8, rounded up to 7.06e-8.
It is ≤ u_eff, and the whole family m = 86,400 at that worst rate stays within 0.01 (0.0061). -/
theorem dp_rho04_fits : (706 / 10 ^ 10 : ℚ) ≤ 1 / 8640000 ∧ (86400 : ℚ) * (706 / 10 ^ 10) ≤ 1 / 100 := by
  constructor <;> norm_num

/-- ρ = .42: interval sup 1.409e-7 > u_eff. So ρ_dom = .4 has a margin of less than .02 in ρ. -/
theorem dp_rho042_fails : (1409 / 10 ^ 10 : ℚ) > 1 / 8640000 := by norm_num

/-- ρ = .44 at r ≥ 3e-4: fine-grid sup 2.734e-7 exceeds even the old u = .01/43,200, correcting the v3
critic's coarse-grid statement "ρ ≤ .44 for r ∈ [3e-4, 1-3e-4]". -/
theorem v3_rho044_claim_fails : (2734 / 10 ^ 10 : ℚ) > (1 / 100) / 43200 := by norm_num

/-- Selection example: in-domain worst case (86,400 tests at 7.06e-8) plus 600 out-of-domain tests at the
ρ = .55, r ≈ 4.9e-4 DP rate 6.97e-6 already exceeds 0.01. -/
theorem selection_example : (86400 : ℚ) * (706 / 10 ^ 10) + 600 * (697 / 10 ^ 8) > 1 / 100 := by norm_num

/-- Three of three seeds detecting a bias is weak evidence of power: if the true power were 0.37,
3/3 would still happen with probability > 0.05. -/
theorem three_of_three_weak : ((37 : ℚ) / 100) ^ 3 > 1 / 20 := by norm_num

end WordEnergy.P50aV4Critic

#print axioms WordEnergy.P50aV4Critic.reject_K_only_bound
#print axioms WordEnergy.P50aV4Critic.exempt_union_bound
#print axioms WordEnergy.P50aV4Critic.trans_mono_state
#print axioms WordEnergy.P50aV4Critic.trans_mono_r
#print axioms WordEnergy.P50aV4Critic.path_mono
#print axioms WordEnergy.P50aV4Critic.count_mono_in_r
#print axioms WordEnergy.P50aV4Critic.interval_bound
#print axioms WordEnergy.P50aV4Critic.family_size_cap1
#print axioms WordEnergy.P50aV4Critic.u_eff_value
#print axioms WordEnergy.P50aV4Critic.dp_rho04_fits
#print axioms WordEnergy.P50aV4Critic.dp_rho042_fails
#print axioms WordEnergy.P50aV4Critic.v3_rho044_claim_fails
#print axioms WordEnergy.P50aV4Critic.selection_example
#print axioms WordEnergy.P50aV4Critic.three_of_three_weak
