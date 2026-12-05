import Mathlib.Data.Rat.Defs
import Mathlib.Algebra.Order.Field.Rat
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Linarith

/-!
# Critic of Draft 50c (G4-0 run 2 re-registration): cost-guard arithmetic

Model of the guard proposed in `notes/PINDAAN_50C_PRADAFTAR_SEMULA_DRAF.md` §3.1:
a stage is a list of dispatched rounds with costs `c`. Every round satisfies `0 ≤ c ≤ w`
(a round that does not return is charged exactly `w`: 4 jobs × timeout × RATE_UPPER), and it is
dispatched only if `s + w + r ≤ cap` at the moment of dispatch (no unchecked round).
Hybrid: `(w, r, cap) = (W, 0.05, 4.0)`. Control (Pindaan 50b): `(4·230·RATE_UPPER, 0, 4.0)`.

This file checks the arithmetic of the model only. That the Python code (to be written after
freezing) dispatches no round without the check, that Modal bills no more than the in-function
seconds × RATE_UPPER, and every timing figure used below, are NOT proved here.
-/

namespace P50cRerun

/-- A valid stage from spend `s`: every round is checked before dispatch. -/
def Good (w r cap : ℚ) : ℚ → List ℚ → Prop
  | _, [] => True
  | s, c :: rest => 0 ≤ c ∧ c ≤ w ∧ s + w + r ≤ cap ∧ Good w r cap (s + c) rest

/-- Spend after the stage. -/
def final (s : ℚ) (l : List ℚ) : ℚ := s + l.sum

/-- A stage may stop after any round (pause, crash, code error): every prefix is valid. -/
theorem good_take (w r cap : ℚ) :
    ∀ (l : List ℚ) (s : ℚ) (n : ℕ), Good w r cap s l → Good w r cap s (l.take n)
  | [], _, _, _ => by simp [Good]
  | _ :: _, _, 0, _ => by simp [Good]
  | c :: rest, s, n + 1, h => by
      obtain ⟨h0, h1, h2, h3⟩ := h
      exact ⟨h0, h1, h2, good_take w r cap rest (s + c) n h3⟩

/-- Main bound: with every round checked, spend never exceeds `max s (cap - r)`. -/
theorem all_checked_bound (w r cap : ℚ) :
    ∀ (l : List ℚ) (s : ℚ), Good w r cap s l → final s l ≤ max s (cap - r)
  | [], s, _ => by simp [final]
  | c :: rest, s, h => by
      obtain ⟨_, h1, h2, h3⟩ := h
      have ih := all_checked_bound w r cap rest (s + c) h3
      have hc : s + c ≤ cap - r := by linarith
      have key : final s (c :: rest) = final (s + c) rest := by simp [final, add_assoc]
      rw [key]
      calc final (s + c) rest ≤ max (s + c) (cap - r) := ih
        _ = cap - r := max_eq_right hc
        _ ≤ max s (cap - r) := le_max_right _ _

/-- Whole G4-0 (smoke spend `s0`, then hybrid, then control): total ≤ cap, and the first
control round fits whenever its worst case is within the reserve. -/
theorem g4_0_total (W wc r cap s0 : ℚ) (hr : 0 ≤ r) (hs0 : s0 ≤ cap - r) (hwc : wc ≤ r)
    (lh lc : List ℚ) (hh : Good W r cap s0 lh) (hc : Good wc 0 cap (final s0 lh) lc) :
    final (final s0 lh) lc ≤ cap ∧ final s0 lh + wc + 0 ≤ cap := by
  have h1 := all_checked_bound W r cap lh s0 hh
  have h1' : final s0 lh ≤ cap - r := le_trans h1 (max_le hs0 le_rfl)
  have h2 := all_checked_bound wc 0 cap lc (final s0 lh) hc
  constructor
  · exact le_trans h2 (max_le (by linarith) (by simp))
  · linarith

/-- RATE_UPPER = 3 × (0.0000131 + 2 × 0.00000222) USD/s, as in `g23_common.py`. -/
def rate : ℚ := 3 * (131 / 10000000 + 2 * (222 / 100000000))

theorem frozen_rates :
    rate = 5262 / 100000000 ∧
      4 * 1800 * rate = 378864 / 1000000 ∧      -- W with STEP_TIMEOUT_S = 1800
      4 * 300 * rate = 63144 / 1000000 ∧        -- W with the proposed 300 s
      4 * 230 * rate = 484104 / 10000000 ∧      -- control round, ≤ reserve 0.05
      (4 * 230 * rate ≤ 5 / 100) ∧
      4 * 450 * rate = 94716 / 1000000 := by    -- one smoke attempt (timeout 450)
  unfold rate; norm_num

/-- Hybrid + control stay ≤ 4.0 and the project stays ≤ 9.50 at the draft numbers
(P = 5.09, smoke 0.00796), whatever the hybrid and control rounds are. -/
theorem frozen_total (lh lc : List ℚ)
    (hh : Good (4 * 1800 * rate) (5 / 100) 4 (796 / 100000) lh)
    (hc : Good (4 * 230 * rate) 0 4 (final (796 / 100000) lh) lc) :
    final (final (796 / 100000) lh) lc ≤ 4 ∧ (509 / 100 : ℚ) + final (final (796 / 100000) lh) lc ≤ 95 / 10 := by
  have h1 := all_checked_bound _ _ _ lh _ hh
  have h1' : final (796 / 100000) lh ≤ 4 - 5 / 100 := le_trans h1 (max_le (by norm_num) le_rfl)
  have h2 := all_checked_bound _ _ _ lc _ hc
  have h2' : final (final (796 / 100000) lh) lc ≤ 4 := le_trans h2 (max_le (by linarith) (by norm_num))
  exact ⟨h2', by linarith⟩

/-- Hole: a smoke attempt that crashes writes no record, so its cost is in no S. One such attempt
plus a hybrid at its bound plus one control round already exceeds 4.0. -/
theorem unrecorded_smoke_hole :
    (94716 / 1000000 : ℚ) + (4 - 5 / 100) + 484104 / 10000000 > 4 := by norm_num

/-- Failed-round tolerance (sufficient condition: after every round, room for one more worst
round): smoke + 900·m·rate + 0.05 + (k + 1)·W ≤ 4.  m = mean billed seconds per (seed, t). -/
def fits (m k W : ℚ) : Prop := 796 / 100000 + 900 * m * rate + 5 / 100 + (k + 1) * W ≤ 4

theorem tolerance_1800 :
    fits 44 3 (4 * 1800 * rate) ∧ ¬ fits 44 4 (4 * 1800 * rate) ∧
      fits 70 0 (4 * 1800 * rate) ∧ ¬ fits 70 1 (4 * 1800 * rate) := by
  unfold fits rate; norm_num

theorem tolerance_300 :
    fits 44 28 (4 * 300 * rate) ∧ ¬ fits 44 29 (4 * 300 * rate) ∧
      fits 70 8 (4 * 300 * rate) ∧ ¬ fits 70 9 (4 * 300 * rate) := by
  unfold fits rate; norm_num

/-- Largest mean step time that still completes with no failure under the hard cap. -/
theorem completable_mean :
    fits (752 / 10) 0 (4 * 1800 * rate) ∧ ¬ fits (753 / 10) 0 (4 * 1800 * rate) ∧
      fits (819 / 10) 0 (4 * 300 * rate) ∧ ¬ fits 82 0 (4 * 300 * rate) := by
  unfold fits rate; norm_num

/-- Draft rule §3.2 at the switch (20 entries, 880 (seed, t) left): S + q·880·1.25·rate + 0.05.
Break-even q is between 66.6 and 67.4 for any S20 in [0.0543, 0.0943]. -/
theorem draft_switch (q S : ℚ) :
    (q ≤ 666 / 10 → S ≤ 943 / 10000 → S + q * (880 * (125 / 100) * rate) + 5 / 100 ≤ 4) ∧
      (674 / 10 ≤ q → 543 / 10000 ≤ S → 4 < S + q * (880 * (125 / 100) * rate) + 5 / 100) := by
  unfold rate
  constructor
  · intro hq hS; norm_num; linarith
  · intro hq hS; norm_num; linarith

/-- numpy percentile 90 of 20 sorted values is x₁₇ + 0.1 (x₁₈ − x₁₇) (0-based). Two slow
entries out of 20 move it little; three slow entries set it to the slow value. -/
theorem p90_twenty :
    (44 + (1 / 10) * (82 - 44) : ℚ) = 478 / 10 ∧ (82 + (1 / 10) * (82 - 82) : ℚ) = 82 ∧
      ((19 : ℚ) * (9 / 10) = 17 + 1 / 10) := by norm_num

/-- Proposed rule: S + mean·880·1.10·rate + 0.05 after 20 entries. Break-even ≈ 76 s. -/
theorem mean_switch (m S : ℚ) :
    (m ≤ 755 / 10 → S ≤ 943 / 10000 → S + m * (880 * (11 / 10) * rate) + 5 / 100 ≤ 4) ∧
      (77 ≤ m → 543 / 10000 ≤ S → 4 < S + m * (880 * (11 / 10) * rate) + 5 / 100) := by
  unfold rate
  constructor
  · intro hm hS; norm_num; linarith
  · intro hm hS; norm_num; linarith

/-- General completion condition with reserve `R` and cap `cap`. -/
def fitsG (m k W R cap : ℚ) : Prop := 796 / 100000 + 900 * m * rate + R + (k + 1) * W ≤ cap

/-- Recommended variant: timeout 300 s, reserve 0.15 (three control rounds), cap 4.0 or 4.3;
the project stays ≤ 9.50 with prior 5.09 and a 0.03 timing probe. -/
theorem recommended_numbers :
    3 * (4 * 230 * rate) ≤ 15 / 100 ∧
      fitsG (797 / 10) 0 (4 * 300 * rate) (15 / 100) 4 ∧ ¬ fitsG (798 / 10) 0 (4 * 300 * rate) (15 / 100) 4 ∧
      fitsG (861 / 10) 0 (4 * 300 * rate) (15 / 100) (43 / 10) ∧
      ¬ fitsG (862 / 10) 0 (4 * 300 * rate) (15 / 100) (43 / 10) ∧
      (509 / 100 : ℚ) + 3 / 100 + 43 / 10 ≤ 95 / 10 := by
  unfold fitsG rate; norm_num

end P50cRerun

#print axioms P50cRerun.good_take
#print axioms P50cRerun.all_checked_bound
#print axioms P50cRerun.g4_0_total
#print axioms P50cRerun.frozen_rates
#print axioms P50cRerun.frozen_total
#print axioms P50cRerun.unrecorded_smoke_hole
#print axioms P50cRerun.tolerance_1800
#print axioms P50cRerun.tolerance_300
#print axioms P50cRerun.completable_mean
#print axioms P50cRerun.draft_switch
#print axioms P50cRerun.p90_twenty
#print axioms P50cRerun.mean_switch
#print axioms P50cRerun.recommended_numbers
