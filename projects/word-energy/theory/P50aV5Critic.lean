import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.Fintype.Prod
import Mathlib.Data.Rat.Defs
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Linarith

/-!
# Critic of draft Pindaan 50a v5 (G4-0 repair, NOT frozen)

Source: `notes/PINDAAN_50A_DRAF_V5.md` §0–§5, §9. Report: `notes/OPUS_PINDAAN_50A_V5_CRITIC.md`.

What is checked here (rational arithmetic and small finite counting only):
* the family size and the margin claimed for r_lo = 1e-3 (DP numbers are Python outputs taken as input);
* the corrected "selection" counts once r_lo = 1e-3 (v5 §4 mixes the r_lo = 3e-4 in-domain term);
* the no-factor calibration failure probability under exchangeability, via counting where the two
  largest of 40 values sit (assumption: all ordered position pairs equally likely, no ties);
* a repeat cannot clear a step that is inconclusive only because of oracle exemptions (deterministic);
* the hybrid PT+CF cost at the project's nominal Modal CPU rate exceeds the v5 guard.

Not proved: any DP value, any tail probability, the Markov null, monotonicity in ρ, the random-walk
model of the calibration simulation, timing numbers (taken from the P48 artifact), any code or G4 result.
-/

namespace WordEnergy.P50aV5Critic

/-- v5 §4: m = 48 · 3 · 300 · (1 + cap), cap = 1. -/
theorem family_size : 48 * 3 * 300 * (1 + 1) = 86400 := by norm_num

/-- u_eff = 0.01 / 86,400. -/
theorem u_eff_value : ((1 : ℚ) / 100) / 86400 = 1 / 8640000 := by norm_num

/-- r_lo = 1e-3, ρ = .4: DP interval sup 2.127e-8 fits, margin ≥ 5.4 (v5 §0 says 5.4×). -/
theorem rlo1e3_rho04_margin :
    (2127 / 10 ^ 11 : ℚ) ≤ 1 / 8640000 ∧ (1 / 8640000 : ℚ) / (2127 / 10 ^ 11) ≥ 54 / 10 := by
  constructor <;> norm_num

/-- r_lo = 1e-3: ρ = .44 still fits (9.273e-8), ρ = .46 fails (1.858e-7). -/
theorem rlo1e3_rho044_fits_rho046_fails :
    (9273 / 10 ^ 11 : ℚ) ≤ 1 / 8640000 ∧ (1858 / 10 ^ 10 : ℚ) > 1 / 8640000 := by
  constructor <;> norm_num

/-- In-domain worst case with r_lo = 1e-3: 86,400 · 2.127e-8 ≤ 0.002 (v5 §4 still quotes 0.0061, the r_lo = 3e-4 value). -/
theorem in_domain_worst_rlo1e3 : (86400 : ℚ) * (2127 / 10 ^ 11) ≤ 1 / 500 := by norm_num

/-- With r_lo = 1e-3 the worst out-of-domain point is ρ = .55, r ≈ 1.015e-3 (DP 3.185e-6):
    about 2,560 such tests break 0.01 (2,600 do, 2,500 do not). -/
theorem selection_rlo1e3_worst :
    (86400 : ℚ) * (2127 / 10 ^ 11) + 2600 * (3185 / 10 ^ 9) > 1 / 100 ∧
    (86400 : ℚ) * (2127 / 10 ^ 11) + 2500 * (3185 / 10 ^ 9) < 1 / 100 := by
  constructor <;> norm_num

/-- v5 §4 says "≈ 2,300 tests at ρ = .55, r ≈ .026 (DP 1.7e-6) suffice". With r_lo = 1e-3 they do not:
    about 4,750 are needed. (2,300 was computed with the r_lo = 3e-4 in-domain term 0.0061.) -/
theorem v5_r026_count_stale :
    (86400 : ℚ) * (2127 / 10 ^ 11) + 2300 * (1719 / 10 ^ 9) < 1 / 100 ∧
    (86400 : ℚ) * (2127 / 10 ^ 11) + 4800 * (1719 / 10 ^ 9) > 1 / 100 := by
  constructor <;> norm_num

/-- Calibration positions 20..39 among the 40 replicate positions. -/
def calPos : Finset (Fin 40) :=
  (Finset.univ : Finset (Fin 20)).map ⟨fun i => ⟨i.val + 20, by omega⟩, by
    intro a b h; apply Fin.ext; simpa using congrArg Fin.val h⟩

/-- Ordered pairs of distinct positions among 40 (where the largest and second-largest value sit). -/
def allPairs : Finset (Fin 40 × Fin 40) := (Finset.univ : Finset (Fin 40)).offDiag

/-- Pairs where both of the two largest values are calibration replicates. -/
def calPairs : Finset (Fin 40 × Fin 40) := calPos.offDiag

theorem allPairs_card : allPairs.card = 1560 := by
  simp [allPairs, Finset.offDiag_card]

theorem calPairs_card : calPairs.card = 380 := by
  simp [calPairs, calPos, Finset.offDiag_card]

/-- Without the factor 1.25: P(≥ 2 of 20 calibration replicates exceed the max of 20 envelope replicates)
    = P(the two largest of 40 are both calibration) = 380/1560 = 19/78 ≈ 0.244 per seed
    (exchangeable, no ties). Over three independent seeds, P(calibration_fail) > 0.56. -/
theorem no_factor_seed_fail : ((380 : ℚ) / 1560) = 19 / 78 ∧ 1 - ((59 : ℚ) / 78) ^ 3 > 56 / 100 := by
  constructor <;> norm_num

/-- If, given the envelope, each of 20 calibration replicates fails independently with prob ≤ 1e-3,
    then P(≥ 2 fail) ≤ C(20,2)·p² = 190e-6 < 2e-4 (pair union bound; arithmetic only). -/
theorem two_of_twenty_small : (190 : ℚ) * (1 / 1000) ^ 2 < 1 / 5000 := by norm_num

/-- A step whose oracle-exempt count alone reaches the guard (≥ 3 of 48) is inconclusive on every attempt:
    the exempt count depends on θ_t only, not on the chain seed. -/
theorem design_only_repeat_futile (design : ℕ) (stoch : ℕ → ℕ) (h : 3 ≤ design) :
    ∀ a, 3 ≤ design + stoch a := fun _ => le_trans h (Nat.le_add_right _ _)

/-- Hybrid PT+CF cost: P48 measured ≈ 2.0 CPU-s per posterior (7,797 s / (27 · 144)); G4-0 needs
    48 · 3 · 300 = 43,200 posterior runs (before repeats). At the project's nominal rate
    1.754e-5 USD/s (`g23_common.RATE`) that is > USD 1.5, the v5 guard. -/
theorem p48_rate : (7797 : ℚ) / (27 * 144) ≥ 2 := by norm_num

theorem hybrid_cost_exceeds_guard : (2 : ℚ) * 43200 * (1754 / 10 ^ 8) > 3 / 2 := by norm_num

end WordEnergy.P50aV5Critic

#print axioms WordEnergy.P50aV5Critic.rlo1e3_rho04_margin
#print axioms WordEnergy.P50aV5Critic.selection_rlo1e3_worst
#print axioms WordEnergy.P50aV5Critic.v5_r026_count_stale
#print axioms WordEnergy.P50aV5Critic.allPairs_card
#print axioms WordEnergy.P50aV5Critic.calPairs_card
#print axioms WordEnergy.P50aV5Critic.no_factor_seed_fail
#print axioms WordEnergy.P50aV5Critic.design_only_repeat_futile
#print axioms WordEnergy.P50aV5Critic.hybrid_cost_exceeds_guard
