import Mathlib.Data.Rat.Defs
import Mathlib.Algebra.Order.Field.Rat
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Linarith

/-!
# Critic of Draft 50c v2 (G4-0 run 2): arithmetic of the frozen numbers

Same model as `P50cRerun.lean`: RATE_UPPER = 3 × (0.0000131 + 2 × 0.00000222) USD/s,
smoke spend 0.00796, W = 4 × 300 × rate, R = 0.15, H = 4.0.

Checked here (arithmetic only):
* `mean_switch_r15`: the v2 projection rule (mean × 1.10 over 880 remaining (seed, t), with
  R = 0.15, not 0.05) breaks even between 73.7 s and 74.6 s for S₂₀ ∈ [0.0543, 0.0943];
  `P50cRerun.mean_switch` (≈ 76 s) used R = 0.05.
* `mean_switch_r15_nolost`: with no lost seconds (S₂₀ = smoke + 20·m·rate), break-even is in (73.9, 74.0).
* `probe_tolerance`: at the measured warm mean 42.8 s the hard cap still completes with ≤ 27 failed
  rounds; at 64 s (42.8 × 1.3 × 1.15, P48 tail and between-session spread) with ≤ 11.
* `prior_and_project`: 5.07 + 0.0123 + 0.0155 ≤ 5.10 and 5.10 + 4.0 ≤ 9.50.

NOT checked: that Modal bills ≤ in-function seconds × rate, any timing figure, or the Python code.
-/

namespace P50cV2Critic

def rate : ℚ := 3 * (131 / 10000000 + 2 * (222 / 100000000))

/-- Projection at entry 20 with R = 0.15 and cap 4.0: S + m·880·1.10·rate + 0.15. -/
theorem mean_switch_r15 (m S : ℚ) :
    (m ≤ 737 / 10 → S ≤ 943 / 10000 → S + m * (880 * (11 / 10) * rate) + 15 / 100 ≤ 4) ∧
      (746 / 10 ≤ m → 543 / 10000 ≤ S → 4 < S + m * (880 * (11 / 10) * rate) + 15 / 100) := by
  unfold rate
  constructor
  · intro hm hS; norm_num; nlinarith
  · intro hm hS; norm_num; nlinarith

/-- Same, with S₂₀ = 0.00796 + 20·m·rate (no lost seconds, 20 single-attempt entries). -/
theorem mean_switch_r15_nolost :
    (796 / 100000 + 20 * (739 / 10) * rate + (739 / 10) * (880 * (11 / 10) * rate) + 15 / 100 ≤ (4 : ℚ)) ∧
      (4 < 796 / 100000 + 20 * (74 : ℚ) * rate + 74 * (880 * (11 / 10) * rate) + 15 / 100) := by
  unfold rate; norm_num

/-- Completion under the hard cap with k failed rounds (room for one more worst round). -/
def fitsG (m k W R cap : ℚ) : Prop := 796 / 100000 + 900 * m * rate + R + (k + 1) * W ≤ cap

theorem probe_tolerance :
    fitsG (428 / 10) 27 (4 * 300 * rate) (15 / 100) 4 ∧ ¬ fitsG (428 / 10) 28 (4 * 300 * rate) (15 / 100) 4 ∧
      fitsG 64 11 (4 * 300 * rate) (15 / 100) 4 ∧ ¬ fitsG 64 12 (4 * 300 * rate) (15 / 100) 4 := by
  unfold fitsG rate; norm_num

theorem prior_and_project :
    (507 / 100 + 123 / 10000 + 155 / 10000 : ℚ) ≤ 510 / 100 ∧ (510 / 100 + 4 : ℚ) ≤ 95 / 10 ∧
      4 * 300 * rate = 63144 / 1000000 := by
  unfold rate; norm_num

end P50cV2Critic

#print axioms P50cV2Critic.mean_switch_r15
#print axioms P50cV2Critic.mean_switch_r15_nolost
#print axioms P50cV2Critic.probe_tolerance
#print axioms P50cV2Critic.prior_and_project
