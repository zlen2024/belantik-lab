import Mathlib.Data.Fintype.BigOperators
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.Field.Basic
import Mathlib.Algebra.Order.Floor.Ring
import Mathlib.Data.Rat.Defs
import Mathlib.Data.Rat.Floor
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity

/-!
# Critic of draft Pindaan 50a v3 (G4-0 repair, NOT frozen)

Source: `notes/PINDAAN_50A_DRAF_V3.md` (commit 90909b6) §2 (rule A, degenerate p-value, k rounding)
and §4 (per-stratum certificate, union bound over m = 144 · T_max = 43,200 tests).
Report: `notes/OPUS_PINDAAN_50A_V3_CRITIC.md`.

Model.  As in `P50aCritic.lean`: a finite type `Ω` with non-negative rational weights `w`;
`prob w E = Σ_{ω ∈ E} w ω`.  Measure theory, `Real` and the Beta/Clopper–Pearson quantile are
not available in the pinned `theory/` build, so the Clopper–Pearson numbers below are SciPy
outputs taken as given (only the arithmetic around them is checked).

Proved here:
* `round_half_up_div4`       : for every natural K, ⌊K/4 + 1/2⌋ = (K + 2) / 4 (natural division).
                                The draft's integer rule `(K + 2)//4` is exactly "round half up".
* `two_sided_degenerate_valid`: if P(all-0) ≤ a and P(all-1) ≤ b, the rule "reject all-0 when 2a < α,
                                reject all-1 when 2b < α" has P(reject) ≤ α.  (This is p = min(1, 2·p_dir).)
* `one_sided_degenerate_invalid`: without the factor 2 (choosing the direction after seeing the trace)
                                the rejection probability can exceed α (Terra's r = 1/2 example, C = 32).
* `filter_only_removes`       : P(reject ∧ tested ∧ step passes) ≤ P(reject region of K).  The τ̂ filter and
                                the step guard can only remove rejections from the unconditional count.
* `conditioning_can_raise_rate` : but a rate *conditional* on passing the guard can be larger than the
                                unconditional rate (relevant to the draft's step-level null wording).
* `adaptive_total_prob`       : if, for every history h (θ_t chosen adaptively), the conditional
                                rejection probability is ≤ u, then the marginal is ≤ u.  This is the
                                assumption the union bound needs.
* `mixture_average_not_sup`   : an average rate ≤ u over a bin does not bound every r in the bin;
                                an adaptive process that sits on the worst r gets the larger rate.
* `union_bound`               : copied from `P50aCritic.lean` (no independence needed).
* arithmetic: 48·3·300 = 43,200; u = 0.01/43,200; 2.107e-7·43,200 ≤ 0.01; 2.4644e-7·43,200 > 0.01;
  step-level ≤14: CP 2.2798e-7 (n = 9.6e7) passes, CP 4.5597e-7 (n = 4.8e7) fails.

Not proved: any Clopper–Pearson quantile, any tail probability, the two-state Markov null,
that THRML chains are independent/unbiased, the Python/JAX code, or any G4 result.
-/

namespace WordEnergy.P50aV3Critic

open Finset
open Classical

variable {Ω : Type*} [Fintype Ω]

/-- Probability of an event on a finite weighted space. -/
noncomputable def prob (w : Ω → ℚ) (E : Set Ω) : ℚ := ∑ ω, if ω ∈ E then w ω else 0

lemma prob_nonneg (w : Ω → ℚ) (hw : ∀ ω, 0 ≤ w ω) (E : Set Ω) : 0 ≤ prob w E :=
  Finset.sum_nonneg (fun ω _ => by by_cases h : ω ∈ E <;> simp [h, hw ω])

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

/-! ## 1. Integer rounding rule of the binomial branch -/

/-- `k = (K + 2) / 4` (natural division) is exactly `⌊K/4 + 1/2⌋` ("round half up"), for all K. -/
theorem round_half_up_div4 (K : ℕ) :
    Int.floor ((K : ℚ) / 4 + 1 / 2) = (((K + 2) / 4 : ℕ) : ℤ) := by
  rw [Int.floor_eq_iff]
  have h := Nat.div_add_mod (K + 2) 4
  have hm := Nat.mod_lt (K + 2) (show 4 > 0 by norm_num)
  have hq : ((K : ℚ) + 2) = 4 * (((K + 2) / 4 : ℕ) : ℚ) + (((K + 2) % 4 : ℕ) : ℚ) := by
    have : ((K + 2 : ℕ) : ℚ) = ((4 * ((K + 2) / 4) + (K + 2) % 4 : ℕ) : ℚ) := by rw [h]
    push_cast at this
    linarith
  have hm' : (((K + 2) % 4 : ℕ) : ℚ) < 4 := by exact_mod_cast hm
  have hm0 : (0 : ℚ) ≤ (((K + 2) % 4 : ℕ) : ℚ) := by positivity
  simp only [Int.cast_natCast]
  constructor <;> linarith

/-! ## 2. Two-sided degenerate p-value -/

/-- Reject an all-0 trace when `2a < α` and an all-1 trace when `2b < α`, where `a`, `b` bound
P(all-0), P(all-1) (e.g. `a = (1-r)^C`, `b = r^C` under the unbiased/independent-chain assumption).
Then the rejection probability is at most `α`. -/
theorem two_sided_degenerate_valid (w : Ω → ℚ) (hw : ∀ ω, 0 ≤ w ω) (Z O : Set Ω) (a b α : ℚ)
    (hZ : prob w Z ≤ a) (hO : prob w O ≤ b) (hα : 0 ≤ α) :
    prob w ((if 2 * a < α then Z else ∅) ∪ (if 2 * b < α then O else ∅)) ≤ α := by
  have h1 : prob w (if 2 * a < α then Z else ∅) ≤ α / 2 := by
    by_cases ha : 2 * a < α
    · rw [if_pos ha]; linarith
    · rw [if_neg ha, prob_empty]; linarith
  have h2 : prob w (if 2 * b < α then O else ∅) ≤ α / 2 := by
    by_cases hb : 2 * b < α
    · rw [if_pos hb]; linarith
    · rw [if_neg hb, prob_empty]; linarith
  have := prob_union_le w hw (if 2 * a < α then Z else ∅) (if 2 * b < α then O else ∅)
  linarith

/-- Without the factor 2: r = 1/2, C = 32 chains each frozen at its start value. P(all-0) = P(all-1) = 2^-32,
the one-sided p-value of either degenerate trace is 2^-32, and at α = 3·2^-33 both are rejected:
P(reject) = 2^-31 > α. -/
theorem one_sided_degenerate_invalid :
    let a : ℚ := 1 / 2 ^ 32
    let α : ℚ := 3 / 2 ^ 33
    a < α ∧ a + a > α := by
  norm_num

/-! ## 3. Filters only remove rejections; conditioning can raise a rate -/

/-- Rejection requires "tested" (τ̂ ≤ 4, not unresolved); the step guard is a further restriction.
So P(reject ∧ tested ∧ guard) ≤ P(K lies in the rejection region), which is a function of K only. -/
theorem filter_only_removes (w : Ω → ℚ) (hw : ∀ ω, 0 ≤ w ω) (RK T G : Set Ω) :
    prob w (RK ∩ T ∩ G) ≤ prob w RK :=
  prob_mono w hw (fun _ h => h.1.1)

/-- A rate conditional on a guard can exceed the unconditional rate:
weights (reject∧pass, noreject∧pass, noreject∧fail) = (1, 1, 98): P(R) = 1/100, P(R | G) = 1/2. -/
theorem conditioning_can_raise_rate :
    let pR : ℚ := 1 / 100
    let pRG : ℚ := 1 / 100
    let pG : ℚ := 2 / 100
    pRG / pG > pR := by
  norm_num

/-! ## 4. Adaptive θ_t: conditional bound ⇒ marginal bound; average over a bin ≠ supremum -/

/-- Histories `H` (the adaptive state, e.g. θ_t and hence (r, ρ) of a posterior) and traces `X`.
Joint weight `π h * k h x`. If for every history the conditional rejection mass is ≤ u times the
conditional total mass, the marginal rejection probability is ≤ u times the total mass. -/
theorem adaptive_total_prob {H X : Type*} [Fintype H] [Fintype X] (π : H → ℚ) (k : H → X → ℚ)
    (hπ : ∀ h, 0 ≤ π h) (R : H → Set X) (u : ℚ)
    (hcond : ∀ h, (∑ x, if x ∈ R h then k h x else 0) ≤ u * ∑ x, k h x) :
    (∑ h, π h * ∑ x, if x ∈ R h then k h x else 0) ≤ u * ∑ h, π h * ∑ x, k h x := by
  rw [Finset.mul_sum]
  refine Finset.sum_le_sum (fun h _ => ?_)
  calc π h * (∑ x, if x ∈ R h then k h x else 0) ≤ π h * (u * ∑ x, k h x) :=
        mul_le_mul_of_nonneg_left (hcond h) (hπ h)
    _ = u * (π h * ∑ x, k h x) := by ring

/-- Two r-values in one bin with per-test rates 0 and 2u (u > 0): the bin average is u (certifiable),
but a process that always lands on the second r has rate 2u > u. -/
theorem mixture_average_not_sup (u : ℚ) (hu : 0 < u) :
    let q0 : ℚ := 0
    let q1 : ℚ := 2 * u
    (q0 + q1) / 2 ≤ u ∧ q1 > u := by
  simp only
  constructor <;> linarith

/-! ## 5. Union bound (copied, no independence) -/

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

/-! ## 6. Arithmetic of §4 (CP quantiles are SciPy values, taken as given) -/

theorem family_size : 48 * 3 * 300 = 43200 := by norm_num

/-- u = 0.01 / 43,200. The SciPy Bonferroni-28 CP bound for 2 of 5e7 (2.1065e-7) is ≤ u. -/
theorem cp2_le_u : (21065 / 10 ^ 11 : ℚ) ≤ (1 / 100) / 43200 := by norm_num

theorem cp2_union : (43200 : ℚ) * (2107 / 10 ^ 10) ≤ 1 / 100 := by norm_num

/-- 3 rejections (CP 2.4644e-7) would break the 0.01 budget. -/
theorem cp3_union_fails : (43200 : ℚ) * (24644 / 10 ^ 11) > 1 / 100 := by norm_num

/-- Step-level null: ≤ 14 rejections. With n = 9.6e7 tests the CP95 bound 2.2798e-7 fits the budget;
with n = 4.8e7 tests (only the ρ ≤ .4 steps pass the guard) the bound 4.5597e-7 does not. -/
theorem step_null_full_n : (43200 : ℚ) * (22798 / 10 ^ 11) ≤ 1 / 100 := by norm_num

theorem step_null_half_n_fails : (43200 : ℚ) * (45597 / 10 ^ 11) > 1 / 100 := by norm_num

/-- Expected rejections per stratum if the rule were exactly calibrated at α* = 2e-7: 10, far above 2. -/
theorem nominal_expected_per_stratum : (2 / 10 ^ 7 : ℚ) * (5 * 10 ^ 7) = 10 := by norm_num

end WordEnergy.P50aV3Critic

#print axioms WordEnergy.P50aV3Critic.round_half_up_div4
#print axioms WordEnergy.P50aV3Critic.two_sided_degenerate_valid
#print axioms WordEnergy.P50aV3Critic.one_sided_degenerate_invalid
#print axioms WordEnergy.P50aV3Critic.filter_only_removes
#print axioms WordEnergy.P50aV3Critic.conditioning_can_raise_rate
#print axioms WordEnergy.P50aV3Critic.adaptive_total_prob
#print axioms WordEnergy.P50aV3Critic.mixture_average_not_sup
#print axioms WordEnergy.P50aV3Critic.union_bound
#print axioms WordEnergy.P50aV3Critic.family_size
#print axioms WordEnergy.P50aV3Critic.cp2_le_u
#print axioms WordEnergy.P50aV3Critic.cp2_union
#print axioms WordEnergy.P50aV3Critic.cp3_union_fails
#print axioms WordEnergy.P50aV3Critic.step_null_full_n
#print axioms WordEnergy.P50aV3Critic.step_null_half_n_fails
#print axioms WordEnergy.P50aV3Critic.nominal_expected_per_stratum
