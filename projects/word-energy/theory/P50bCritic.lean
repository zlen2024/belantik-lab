import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.GroupWithZero.Finset
import Mathlib.Data.Finset.Powerset
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.Fintype.Pi
import Mathlib.Data.Rat.Defs
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity

/-!
# Critic of draft Pindaan 50b (G4-0 `control` stage): tail bound for the count of flagged runs

Source: `notes/PINDAAN_50B_DRAF.md` §2 (pass if the CF arm has at most 4/80 flagged runs and the
OLD arm has at least 18/20 flagged runs on T1 and on T2).  Report: `notes/OPUS_PINDAAN_50B_CRITIC.md`.

Model.  `n` independent runs; run `i` is "flagged" with probability `q i ∈ [0, 1]`.  The finite
probability space is `Fin n → Bool` with product weights.  Claim: if every `q i ≤ qmax` then
P(at least `k` runs flagged) ≤ choose n k * qmax ^ k.  The bound uses only independence of the
runs; it says nothing about the value of `q i`, which comes from outside Lean.
-/

open Finset

namespace P50bCritic

variable {n : ℕ}

/-- Product weight of an outcome. -/
def wt (q : Fin n → ℚ) (x : Fin n → Bool) : ℚ := ∏ i, if x i then q i else 1 - q i

/-- The set of flagged runs in an outcome. -/
def succ (x : Fin n → Bool) : Finset (Fin n) := univ.filter (fun i => x i = true)

lemma wt_nonneg (q : Fin n → ℚ) (h0 : ∀ i, 0 ≤ q i) (h1 : ∀ i, q i ≤ 1) (x : Fin n → Bool) :
    0 ≤ wt q x := by
  unfold wt
  apply Finset.prod_nonneg
  intro i _
  cases x i
  · simp only [Bool.false_eq_true, if_false]; linarith [h1 i]
  · simp only [if_true]; exact h0 i

/-- The weights sum to one. -/
lemma sum_wt (q : Fin n → ℚ) : ∑ x : Fin n → Bool, wt q x = 1 := by
  unfold wt
  have h := Fintype.prod_sum (fun (i : Fin n) (b : Bool) => if b = true then q i else 1 - q i)
  rw [← h]
  simp [Fintype.sum_bool]

/-- P(every run in `S` is flagged) = ∏_{i ∈ S} q i. -/
lemma sum_wt_subset (q : Fin n → ℚ) (S : Finset (Fin n)) :
    ∑ x : Fin n → Bool, (if S ⊆ succ x then wt q x else 0) = ∏ i ∈ S, q i := by
  have key : ∀ x : Fin n → Bool, (if S ⊆ succ x then wt q x else 0) =
      ∏ i, (if x i then q i else (if i ∈ S then 0 else 1 - q i)) := by
    intro x
    by_cases hS : S ⊆ succ x
    · rw [if_pos hS]; unfold wt
      apply Finset.prod_congr rfl
      intro i _
      by_cases hi : i ∈ S
      · have : x i = true := by
          have := hS hi; simp [succ] at this; exact this
        simp [this]
      · simp [hi]
    · rw [if_neg hS]
      obtain ⟨i, hiS, hix⟩ := Finset.not_subset.mp hS
      have hxi : x i = false := by simpa [succ] using hix
      symm
      apply Finset.prod_eq_zero (Finset.mem_univ i)
      simp [hxi, hiS]
  have h := Fintype.prod_sum (fun (i : Fin n) (b : Bool) => if b = true then q i else (if i ∈ S then 0 else 1 - q i))
  rw [Finset.sum_congr rfl (fun x _ => key x), ← h]
  simp only [Fintype.sum_bool, if_true, Bool.false_eq_true, if_false]
  rw [← Finset.prod_filter_mul_prod_filter_not univ (fun i => i ∈ S)]
  have hA : ∏ i ∈ univ.filter (fun i => i ∈ S), (q i + if i ∈ S then 0 else 1 - q i) = ∏ i ∈ S, q i := by
    rw [Finset.filter_mem_eq_inter, Finset.univ_inter]
    apply Finset.prod_congr rfl; intro i hi; simp [hi]
  have hB : ∏ i ∈ univ.filter (fun i => i ∉ S), (q i + if i ∈ S then 0 else 1 - q i) = 1 := by
    apply Finset.prod_eq_one; intro i hi
    simp only [Finset.mem_filter] at hi
    simp [hi.2]
  rw [hA, hB, mul_one]

/-- Main claim: P(at least k flagged) ≤ choose n k * qmax ^ k. -/
theorem at_least_k_le (q : Fin n → ℚ) (qmax : ℚ) (h0 : ∀ i, 0 ≤ q i) (h1 : ∀ i, q i ≤ 1)
    (hq : ∀ i, q i ≤ qmax) (k : ℕ) :
    ∑ x : Fin n → Bool, (if k ≤ (succ x).card then wt q x else 0) ≤ (n.choose k : ℚ) * qmax ^ k := by
  classical
  have step : ∀ x : Fin n → Bool, (if k ≤ (succ x).card then wt q x else 0) ≤
      ∑ S ∈ (univ : Finset (Fin n)).powersetCard k, (if S ⊆ succ x then wt q x else 0) := by
    intro x
    have hw := wt_nonneg q h0 h1 x
    have hnn : ∀ S ∈ (univ : Finset (Fin n)).powersetCard k, 0 ≤ (if S ⊆ succ x then wt q x else 0) := by
      intro S _; split_ifs <;> simp [hw]
    by_cases hk : k ≤ (succ x).card
    · rw [if_pos hk]
      obtain ⟨T, hT, hTc⟩ := Finset.exists_subset_card_eq hk
      have hmem : T ∈ (univ : Finset (Fin n)).powersetCard k :=
        Finset.mem_powersetCard.mpr ⟨Finset.subset_univ T, hTc⟩
      have := Finset.single_le_sum hnn hmem
      simpa [hT] using this
    · rw [if_neg hk]; exact Finset.sum_nonneg hnn
  calc ∑ x : Fin n → Bool, (if k ≤ (succ x).card then wt q x else 0)
      ≤ ∑ x : Fin n → Bool, ∑ S ∈ (univ : Finset (Fin n)).powersetCard k, (if S ⊆ succ x then wt q x else 0) :=
        Finset.sum_le_sum (fun x _ => step x)
    _ = ∑ S ∈ (univ : Finset (Fin n)).powersetCard k, ∏ i ∈ S, q i := by
        rw [Finset.sum_comm]; apply Finset.sum_congr rfl; intro S _; exact sum_wt_subset q S
    _ ≤ ∑ S ∈ (univ : Finset (Fin n)).powersetCard k, qmax ^ k := by
        apply Finset.sum_le_sum; intro S hS
        have hc : S.card = k := (Finset.mem_powersetCard.mp hS).2
        calc ∏ i ∈ S, q i ≤ ∏ _i ∈ S, qmax :=
              Finset.prod_le_prod₀ (fun i _ => h0 i) (fun i _ => hq i)
          _ = qmax ^ k := by rw [Finset.prod_const, hc]
    _ = (n.choose k : ℚ) * qmax ^ k := by
        rw [Finset.sum_const, Finset.card_powersetCard, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]

/-- CF arm: 80 runs, fail at ≥ 5 flagged.  With per-run flag probability ≤ 1/1000 the false-failure
probability is ≤ 2.5e-8; with ≤ 1/100 it is ≤ 2.5e-3. -/
theorem cf_arm_q_1e3 : ((80 : ℕ).choose 5 : ℚ) * (1/1000 : ℚ) ^ 5 ≤ 1/40000000 := by
  rw [Nat.choose_eq_factorial_div_factorial (by norm_num)]; norm_num [Nat.factorial]

theorem cf_arm_q_1e2 : ((80 : ℕ).choose 5 : ℚ) * (1/100 : ℚ) ^ 5 ≤ 1/400 := by
  rw [Nat.choose_eq_factorial_div_factorial (by norm_num)]; norm_num [Nat.factorial]

/-- OLD arm on one target: 20 runs, fail at ≥ 3 not flagged.  With per-run "not flagged"
probability ≤ 3/1000 the failure probability is ≤ 3.1e-5. -/
theorem old_arm_q : ((20 : ℕ).choose 3 : ℚ) * (3/1000 : ℚ) ^ 3 ≤ 31/1000000 := by
  rw [Nat.choose_eq_factorial_div_factorial (by norm_num)]; norm_num [Nat.factorial]

/-- Sanity: the weights form a probability distribution on a nontrivial instance. -/
example : ∑ x : Fin 3 → Bool, wt (fun _ => (1/4 : ℚ)) x = 1 := sum_wt _

end P50bCritic
