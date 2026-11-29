import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

/-!
# R5 critic (Pindaan 23): why block Gibbs can lock the selector spin `h`

Source: `notes/SENSE_MECHANISM_GATE_PROTOCOL.md` §R5.1 (star graph; block 0 = {h}); `notes/R5_CRITIC.md`.

In the mapped star Ising graph, `h` interacts only with the leaves through `Σ_d κ_d Σ_j u_{j,d}`.
Write `x = b_h + Σ_d κ_d Σ_j u_{j,d}` for the total field on `h` given the current leaves. With
log-weight `h·x` for `h ∈ {-1,+1}`:

1. `cond_plus`: `P(h = +1 | leaves) = e^x / (e^x + e^{-x}) = 1 / (1 + e^{-2x})` (logistic of `2x`).
2. `flip_from_plus_le`: the probability that the block-0 update moves `h` from `+1` to `-1`,
   `e^{-x} / (e^x + e^{-x})`, is at most `e^{-2x}`.
3. `no_flip_lower_bound`: if each of `n` sweeps flips `h` with probability at most `ε ≤ 1`
   (worst case taken independently per sweep), the probability of never flipping, `(1-ε)^n`, is at least `1 - n ε`.

These are elementary facts about the two-state conditional and a Bernoulli inequality. They do NOT prove anything about
the JAX/THRML code, the leaves' own dynamics, the actual value of `x` in a run, or mixing time of the full chain.
-/

namespace WordEnergy.R5Critic

open Real

/-- The conditional of a single ±1 spin with log-weight `h * x` is a logistic of `2x`. -/
theorem cond_plus (x : ℝ) : exp x / (exp x + exp (-x)) = 1 / (1 + exp (-2 * x)) := by
  have h1 : exp (-2 * x) = exp (-x) / exp x := by
    rw [← Real.exp_sub]; ring_nf
  rw [h1]
  have hx : 0 < exp x := exp_pos x
  field_simp

/-- Probability that the heat-bath update moves `h` from `+1` to `-1` is at most `e^{-2x}`. -/
theorem flip_from_plus_le (x : ℝ) : exp (-x) / (exp x + exp (-x)) ≤ exp (-2 * x) := by
  have hx : 0 < exp x := exp_pos x
  have hmx : 0 < exp (-x) := exp_pos (-x)
  have step : exp (-x) / (exp x + exp (-x)) ≤ exp (-x) / exp x :=
    div_le_div_of_nonneg_left hmx.le hx (by linarith)
  have eq : exp (-x) / exp x = exp (-2 * x) := by
    rw [← Real.exp_sub]; ring_nf
  linarith [step, eq.le, eq.ge]

/-- Bernoulli: never flipping in `n` sweeps, each with flip probability at most `ε ≤ 1`, has probability `≥ 1 - nε`. -/
theorem no_flip_lower_bound (ε : ℝ) (n : ℕ) (_h0 : 0 ≤ ε) (h1 : ε ≤ 1) :
    1 - (n : ℝ) * ε ≤ (1 - ε) ^ n := by
  have := one_add_mul_le_pow (a := -ε) (by linarith) n
  have e : (1 : ℝ) + (n : ℝ) * (-ε) = 1 - n * ε := by ring
  have e2 : (1 : ℝ) + -ε = 1 - ε := by ring
  rw [e, e2] at this
  exact this

end WordEnergy.R5Critic

#print axioms WordEnergy.R5Critic.cond_plus
#print axioms WordEnergy.R5Critic.flip_from_plus_le
#print axioms WordEnergy.R5Critic.no_flip_lower_bound
