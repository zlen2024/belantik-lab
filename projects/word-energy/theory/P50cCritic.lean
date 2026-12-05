import Mathlib.Data.Rat.Defs
import Mathlib.Algebra.Order.Field.Rat
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Linarith

/-!
# P50c critic: what the hybrid cost guard really bounds

Model of the frozen client code `scripts/modal_g4_0a.py` (hybrid, send_step, resend_over_cap):
a run is a list of rounds `(checked, cost)`. A round costs `0 ≤ c ≤ w`
(w = 4 jobs × 1800 s × RATE_UPPER). A checked round is sent only if `s + w + r ≤ cap`
(r = control reserve). The first round of attempt 0 is checked by the step projection
(which in Draft 50c is `s + W + r ≤ cap` with `W ≥ w`, so it implies the same check).
Every resend is checked by `resend_over_cap`. The first round of attempt 1 is NOT checked,
but it always follows a checked round (the last round of attempt 0), so two unchecked rounds
never follow each other. `free = true` means "the next round may be unchecked".

This file checks the arithmetic of the bound; it does not check that the Python code matches
the model (that mapping is a reading of the code, labelled [Inferens] in the critic note).
-/

namespace P50cCritic

/-- A valid run from spend `s`. -/
def Good (w r cap : ℚ) : ℚ → Bool → List (Bool × ℚ) → Prop
  | _, _, [] => True
  | s, free, (chk, c) :: rest =>
      0 ≤ c ∧ c ≤ w ∧ (chk = true → s + w + r ≤ cap) ∧ (chk = false → free = true) ∧
        Good w r cap (s + c) chk rest

/-- Spend after the run. -/
def final (s : ℚ) (l : List (Bool × ℚ)) : ℚ := s + (l.map Prod.snd).sum

/-- Any prefix of a valid run is a valid run (a run may stop after any round). -/
theorem good_take (w r cap : ℚ) :
    ∀ (l : List (Bool × ℚ)) (s : ℚ) (free : Bool) (n : ℕ),
      Good w r cap s free l → Good w r cap s free (l.take n)
  | [], _, _, _, _ => by simp [Good]
  | _ :: _, _, _, 0, _ => by simp [Good]
  | (chk, c) :: rest, s, free, n + 1, h => by
      obtain ⟨h0, h1, h2, h3, h4⟩ := h
      exact ⟨h0, h1, h2, h3, good_take w r cap rest (s + c) chk n h4⟩

/-- Main bound: spend never exceeds `cap - r + w`. -/
theorem spend_bound (w r cap : ℚ) (hw : 0 ≤ w) :
    ∀ (l : List (Bool × ℚ)) (s : ℚ) (free : Bool),
      Good w r cap s free l →
      (if free then s ≤ cap - r else s ≤ cap - r + w) →
      final s l ≤ cap - r + w
  | [], s, free, _, hs => by
      cases free <;> simp [final] at hs ⊢ <;> linarith
  | (chk, c) :: rest, s, free, h, hs => by
      obtain ⟨h0, h1, h2, h3, h4⟩ := h
      have key : final s ((chk, c) :: rest) = final (s + c) rest := by
        simp [final, add_assoc]
      rw [key]
      apply spend_bound w r cap hw rest (s + c) chk h4
      cases chk with
      | true =>
          have := h2 rfl
          simp; linarith
      | false =>
          have hf := h3 rfl
          subst hf
          simp at hs ⊢; linarith

/-- Instance at the frozen numbers: G4-0 spend ≤ 4.0 - 0.05 + w, and the project stays ≤ 9.50. -/
theorem frozen_numbers :
    let w : ℚ := 4 * 1800 * (5262 / 100000000)
    (4 : ℚ) - 5/100 + w = 4328864 / 1000000 ∧
      (507 / 100 : ℚ) + (4 - 5/100 + w) ≤ 95 / 10 ∧ (4 : ℚ) < 4 - 5/100 + w := by
  norm_num

/-- The bound is reached even when the step check uses W = 2w: one resend in attempt 0
then the unchecked first round of attempt 1 ends at 4.328864 > 4.0. -/
theorem two_round_W_not_enough :
    let w : ℚ := 4 * 1800 * (5262 / 100000000)
    let s0 : ℚ := 4 - 5/100 - 2 * w
    s0 + 2 * w + 5/100 ≤ 4 ∧
      Good w (5/100) 4 s0 false [(true, w), (true, w), (false, w)] ∧
      4 < final s0 [(true, w), (true, w), (false, w)] := by
  refine ⟨by norm_num, ?_, ?_⟩
  · simp only [Good]; norm_num
  · simp only [final]; norm_num

/-- Probe switch point (10 records, 891 steps left, spend ≥ 0): if two of the ten records are
cold (≈ 82 s), the sorted 9th and 10th values are both 82, so p90 = 82 and the frozen formula
pauses again; with one cold record and nine at 44 s, p90 = 47.8 and it continues. -/
theorem switch_point (spent : ℚ) (h : 0 ≤ spent) :
    let k : ℚ := 891 * (125/100) * (5262 / 100000000)
    (4 : ℚ) < spent + (82 + (1/10) * (82 - 82)) * k + 5/100 ∧
      (44 + (1/10) * (82 - 44) : ℚ) = 478/10 ∧
      ((478/10 : ℚ) * k + 5/100 + 1/10 ≤ 4) := by
  refine ⟨?_, by norm_num, by norm_num⟩
  norm_num; linarith

end P50cCritic

#print axioms P50cCritic.good_take
#print axioms P50cCritic.spend_bound
#print axioms P50cCritic.frozen_numbers
#print axioms P50cCritic.two_round_W_not_enough
#print axioms P50cCritic.switch_point
