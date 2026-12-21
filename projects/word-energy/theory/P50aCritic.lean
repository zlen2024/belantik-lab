import Mathlib.Data.Fintype.BigOperators
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.Field.Basic
import Mathlib.Data.Rat.Defs
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity

/-!
# Critic of draft Pindaan 50a (G4-0 repair, NOT frozen): union bound, degenerate p-value, z* identity

Source: `notes/PINDAAN_50A_DRAF_V2.md` §2 (rule R2, degenerate p-value) and §4 (union bound 72,000 · α*).
Report: `notes/OPUS_PINDAAN_50A_CRITIC.md`.

Model.  A *finite* probability space: a finite type `Ω` with non-negative rational weights `w`
(total mass is not even needed for the inequalities).  `prob w E = Σ_{ω ∈ E} w ω`.
Measure-theoretic Mathlib (`MeasureTheory`, `Probability`) and `Real` are not built in the pinned
`theory/` environment, so the statements are made on finite spaces with rational weights.

Proved:
* `union_bound`         : m events, each of probability ≤ u  ⇒  P(union) ≤ m · u.  No independence is used.
* `all_zero_le_each`    : P(all readings of one chain are 0) ≤ P(reading k is 0), for every k.
* `all_zero_le_average` : n · P(all readings 0) ≤ Σ_k P(reading k is 0).  No stationarity, no Markov property.
* `all_zero_le_of_mean` : if the average marginal P(reading = 0) is q (expected chain readout 1 - q),
                          then P(all readings 0) ≤ q.  With q = 1 - r this is the draft's per-chain bound,
                          valid under "expected readout of each chain equals r" (weaker than stationarity).
* `indep_all_zero`      : C chains that are independent by construction (product weights on `Fin C → S`):
                          P(every chain all-zero) = (P(one chain all-zero))^C.
* `indep_all_zero_le_pow` : if one chain is all-zero with probability ≤ q, then all C are with prob. ≤ q^C.
* `nonstationary_counterexample` : start at state 0, r = 9/20, ρ = 999/1000, warm-up 200, 100 kept readings:
                          ((1-r) + r ρ^200)(1 - r(1-ρ))^99 > 1 - r.  The per-chain bound fails without the
                          unbiasedness hypothesis.  (The closed form is taken as given; only arithmetic is checked.)
* `zstar_sq_identity`   : if τ̂ = N/ESS ≥ 1 (floor inactive), ESS = v_x·C/v_m ("chains as batches"), then
                          z*² = z_b² · v_x/(r(1-r)), where z_b = (m - r)/√(v_m/C) is the between-chain statistic.
                          So the "repaired" z* is the between-chain t-type statistic rescaled by ≈ 1 under the null.

Not proved: that THRML/PT chains are independent or unbiased; any tail probability (t₃₁, normal, binomial,
Clopper–Pearson); the closed form of the Markov chain probability; the Python code; any G4 outcome.
-/

namespace WordEnergy.P50aCritic

open Finset
open Classical

variable {Ω : Type*} [Fintype Ω]

/-- Probability of an event on a finite weighted space. -/
noncomputable def prob (w : Ω → ℚ) (E : Set Ω) : ℚ := ∑ ω, if ω ∈ E then w ω else 0

lemma prob_mono (w : Ω → ℚ) (hw : ∀ ω, 0 ≤ w ω) {E F : Set Ω} (h : E ⊆ F) : prob w E ≤ prob w F := by
  unfold prob
  refine Finset.sum_le_sum (fun ω _ => ?_)
  by_cases hE : ω ∈ E
  · simp [hE, h hE]
  · by_cases hF : ω ∈ F <;> simp [hE, hF, hw ω]

/-- (a) Union bound over a finite family of `m` tests. -/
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

/-- (b1) "All readings 0" is contained in "reading `j` is 0". -/
theorem all_zero_le_each (w : Ω → ℚ) (hw : ∀ ω, 0 ≤ w ω) {n : ℕ} (A : Fin n → Set Ω) (j : Fin n) :
    prob w (⋂ k, A k) ≤ prob w (A j) :=
  prob_mono w hw (Set.iInter_subset _ j)

/-- (b2) `n · P(all 0) ≤ Σ_k P(reading k = 0)`. -/
theorem all_zero_le_average (w : Ω → ℚ) (hw : ∀ ω, 0 ≤ w ω) {n : ℕ} (A : Fin n → Set Ω) :
    (n : ℚ) * prob w (⋂ k, A k) ≤ ∑ k, prob w (A k) := by
  calc (n : ℚ) * prob w (⋂ k, A k) = ∑ _k : Fin n, prob w (⋂ k, A k) := by
        simp [Finset.sum_const, nsmul_eq_mul]
    _ ≤ ∑ k, prob w (A k) := Finset.sum_le_sum (fun j _ => all_zero_le_each w hw A j)

/-- (b3) If the average marginal probability of a 0 reading is `q`, then `P(all 0) ≤ q`. -/
theorem all_zero_le_of_mean (w : Ω → ℚ) (hw : ∀ ω, 0 ≤ w ω) {n : ℕ} (hn : n ≠ 0) (A : Fin n → Set Ω)
    (q : ℚ) (hmean : ∑ k, prob w (A k) = (n : ℚ) * q) : prob w (⋂ k, A k) ≤ q := by
  have h := all_zero_le_average w hw A
  rw [hmean] at h
  have hpos : (0 : ℚ) < n := by exact_mod_cast Nat.pos_of_ne_zero hn
  exact le_of_mul_le_mul_left h hpos

/-- (b4) `C` chains independent by construction: product weights on `Fin C → S`. -/
theorem indep_all_zero {S : Type*} [Fintype S] (w : S → ℚ) (D : Set S) (C : ℕ) :
    prob (fun x : Fin C → S => ∏ c, w (x c)) {x | ∀ c, x c ∈ D} = (prob w D) ^ C := by
  unfold prob
  have hpt : ∀ x : Fin C → S, (if x ∈ {x : Fin C → S | ∀ c, x c ∈ D} then ∏ c, w (x c) else 0)
      = ∏ c, (if x c ∈ D then w (x c) else 0) := by
    intro x
    by_cases hx : ∀ c, x c ∈ D
    · have hx' : x ∈ {x : Fin C → S | ∀ c, x c ∈ D} := hx
      rw [if_pos hx']
      exact Finset.prod_congr rfl (fun c _ => by rw [if_pos (hx c)])
    · have hx' : x ∉ {x : Fin C → S | ∀ c, x c ∈ D} := hx
      rw [if_neg hx']
      push_neg at hx
      obtain ⟨c, hc⟩ := hx
      exact (Finset.prod_eq_zero (Finset.mem_univ c) (by rw [if_neg hc])).symm
  trans ∑ x : Fin C → S, ∏ c, (if x c ∈ D then w (x c) else 0)
  · exact Finset.sum_congr rfl (fun x _ => by convert hpt x)
  rw [← Fintype.prod_sum (fun (_ : Fin C) (s : S) => if s ∈ D then w s else 0)]
  simp [Finset.prod_const]

theorem indep_all_zero_le_pow {S : Type*} [Fintype S] (w : S → ℚ) (hw : ∀ s, 0 ≤ w s) (D : Set S) (C : ℕ)
    (q : ℚ) (hq : prob w D ≤ q) :
    prob (fun x : Fin C → S => ∏ c, w (x c)) {x | ∀ c, x c ∈ D} ≤ q ^ C := by
  rw [indep_all_zero]
  have h0 : 0 ≤ prob w D := Finset.sum_nonneg (fun s _ => by by_cases hs : s ∈ D <;> simp [hs, hw s])
  exact pow_le_pow_left₀ h0 hq C

/-- (b5) Without unbiasedness the per-chain bound fails (non-stationary start at 0). -/
theorem nonstationary_counterexample :
    ((11 / 20 : ℚ) + 9 / 20 * (999 / 1000) ^ 200) * (1 - 9 / 20 * (1 / 1000)) ^ 99 > 11 / 20 := by
  norm_num

/-- (c) z* with τ̂ = N/ESS (floor inactive) equals the between-chain statistic rescaled (squared form). -/
theorem zstar_sq_identity (C n m r vx vm : ℚ) (hC : 0 < C) (hn : 0 < n) (hvx : 0 < vx) (hvm : 0 < vm)
    (hr0 : 0 < r) (hr1 : r < 1) (hfloor : 1 ≤ (C * n) / (vx * C / vm)) :
    (m - r) ^ 2 / (r * (1 - r) / ((C * n) / max 1 ((C * n) / (vx * C / vm))))
      = (m - r) ^ 2 / (vm / C) * (vx / (r * (1 - r))) := by
  rw [max_eq_right hfloor]
  have h1r : 0 < 1 - r := by linarith
  have hCn : 0 < C * n := mul_pos hC hn
  field_simp

end WordEnergy.P50aCritic

#print axioms WordEnergy.P50aCritic.union_bound
#print axioms WordEnergy.P50aCritic.all_zero_le_each
#print axioms WordEnergy.P50aCritic.all_zero_le_average
#print axioms WordEnergy.P50aCritic.all_zero_le_of_mean
#print axioms WordEnergy.P50aCritic.indep_all_zero
#print axioms WordEnergy.P50aCritic.indep_all_zero_le_pow
#print axioms WordEnergy.P50aCritic.nonstationary_counterexample
#print axioms WordEnergy.P50aCritic.zstar_sq_identity
