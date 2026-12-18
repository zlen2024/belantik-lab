import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

/-! The context-independent SGNS logit in word_energy/w2e/train.py
uses the target prior p, negative sampling probability q and k negatives.
The statement concerns positive probabilities and does not assume that the
trained embeddings attain an optimum. -/

theorem w2e_sgns_null_odds (p q k : ℝ) (hp : 0 < p) (hq : 0 < q) (hk : 0 < k) :
    Real.exp (Real.log (p / q) - Real.log k) = p / (k * q) := by
  rw [sub_eq_add_neg, Real.exp_add, Real.exp_neg, Real.exp_log (div_pos hp hq),
    Real.exp_log hk]
  field_simp

theorem w2e_sgns_null_probability (p q k : ℝ) (hp : 0 < p) (hq : 0 < q) (hk : 0 < k) :
    let o := Real.exp (Real.log (p / q) - Real.log k)
    o / (1 + o) = p / (p + k * q) := by
  dsimp only
  rw [w2e_sgns_null_odds p q k hp hq hk]
  have hs : p + k * q ≠ 0 := ne_of_gt (add_pos hp (mul_pos hk hq))
  have ht : 1 + p / (k * q) ≠ 0 := ne_of_gt (add_pos zero_lt_one (div_pos hp (mul_pos hk hq)))
  field_simp [hs, ht, ne_of_gt hk, ne_of_gt hq]
  ring

#print axioms w2e_sgns_null_odds
#print axioms w2e_sgns_null_probability
