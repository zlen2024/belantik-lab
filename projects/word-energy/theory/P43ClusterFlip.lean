import Mathlib.Analysis.SpecialFunctions.Log.Deriv

/-!
# P43 (Pindaan 43): exactness of the cluster-flip Metropolis move

Source: `notes/SENSE_MECHANISM_GATE_PROTOCOL.md` Pindaan 43 (F4).
1. A gadget auxiliary term `t (a x + b y)` is unchanged when `t`, `x`, `y` are all negated, so flipping a cue's leaves together
   with the auxiliaries of its internal edges changes the weight only through the logical terms.
2. For a proposal that is an involution `f` (`f (f x) = x`) with Metropolis acceptance `min(1, π(f x)/π x)`, the probability flow
   `x → f x` equals the flow `f x → x` (detailed balance), so the move preserves `π`.
These are algebraic statements; they do not check the code, the energies used in the implementation, or mixing.
-/

namespace WordEnergy.P43ClusterFlip

theorem aux_term_invariant (a b x y t : ℝ) : t * (a * x + b * y) = (-t) * (a * (-x) + b * (-y)) := by ring

theorem mh_flow (a b : ℝ) (ha : 0 < a) (hb : 0 < b) : a * min 1 (b / a) = b * min 1 (a / b) := by
  rcases le_total a b with h | h
  · rw [min_eq_left ((one_le_div ha).mpr h), min_eq_right ((div_le_one hb).mpr h)]
    field_simp
  · rw [min_eq_right ((div_le_one ha).mpr h), min_eq_left ((one_le_div hb).mpr h)]
    field_simp

/-- Detailed balance for a Metropolis move with an involutive proposal. -/
theorem involution_detailed_balance {α : Type*} (π : α → ℝ) (hπ : ∀ x, 0 < π x) (f : α → α) (hf : ∀ x, f (f x) = x) (x : α) :
    π x * min 1 (π (f x) / π x) = π (f x) * min 1 (π (f (f x)) / π (f x)) := by
  rw [hf x]; exact mh_flow (π x) (π (f x)) (hπ x) (hπ (f x))

end WordEnergy.P43ClusterFlip

#print axioms WordEnergy.P43ClusterFlip.aux_term_invariant
#print axioms WordEnergy.P43ClusterFlip.involution_detailed_balance
