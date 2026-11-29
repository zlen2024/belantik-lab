import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

/-!
# Critic, Pindaan 19 (soft vs hard responsibility surrogate in IB2)

Source: `notes/SENSE_MECHANISM_GATE_PROTOCOL.md` §P19.2 (freeze commit `49c971a`);
code `scripts/run_ising_b_softhard.py::make_functions` and `word_energy/ising_selector_b.py::per_position_loss`
(commit `2a1bc73`). Two selector components `z = 0 (h = +1), z = 1 (h = -1)`.

Notation for one window and one held-out cue `j`:
* `a0, a1 > 0`: unnormalised weights `ρ(h) · Π_{i≠j} p(c_i|h)` (so `q_j(h) = a_h / (a0 + a1)`);
* `p0, p1 > 0`: `p(c_j | w, h)`;
* `r0, r1 ∈ (0,1]`: prior `ρ_w(h)`.

Statements:
* `loo_as_mixture`: the leave-one-out predictive `Σ a_h p_h / Σ a_h` equals `Σ q_h p_h` (the original IB2 loss
  is `-log Σ_h q_j(h) p(c_j|h)`).
* `jensen_two`: `q0 log p0 + q1 log p1 ≤ log (q0 p0 + q1 p1)` for weights `q0 + q1 = 1`, `q ≥ 0`
  (elementary proof via `log x ≤ x - 1`; the convexity library is not built in this environment).
* `soft_surrogate_ge_loo`: with `q = q_j` and `ρ ≤ 1`, the per-position soft surrogate
  `-Σ q_h (log ρ_h + log p_h)` is ≥ the per-position LOO cross-entropy `-log Σ q_h p_h`. So the soft surrogate VALUE
  is an upper bound on the original loss. This is a statement about values at one parameter point; it does NOT say
  the stop-gradient update follows the gradient of the LOO loss or of the bound.
* `sigmoid_lt_one`, `hard_all_zero_no_stationary`: with `σ(π) = 1/(1+exp(-π))`, if every hard responsibility of a
  center is on `z = 0` (mean indicator `1`), then the prior-term stationarity condition `σ(π) = mean` has no solution
  and `σ(π) - 1 < 0` for every `π` (the sign of the π-gradient of `-Σ_n log ρ(h_n)` never changes).
* `hard_assignment_locked`: if the prior log-odds `π` exceeds the sum of absolute other-cue log-likelihood ratios
  `Σ_i |Δ_i|`, the hard argmax is `z = 0` whatever the cues. Together with the previous item this is an absorbing
  (runaway) configuration of the hard prior update. Whether training enters it is an empirical question.

Exact real arithmetic only. Nothing about floating point, Adam, clipping, sampling, AUC, R4, text or hardware.
The gradient formula `∂/∂π [-(m log σ(π) + (1-m) log(1-σ(π)))] = σ(π) - m` is a standard hand derivation and
is NOT formalised here (the derivative modules are not built in the pinned environment).
-/

namespace WordEnergy.P19Critic

open Real

theorem loo_as_mixture (a0 a1 p0 p1 : ℝ) (h : 0 < a0 + a1) :
    (a0 * p0 + a1 * p1) / (a0 + a1) = (a0 / (a0 + a1)) * p0 + (a1 / (a0 + a1)) * p1 := by
  field_simp

theorem jensen_two (q0 q1 p0 p1 : ℝ) (hq0 : 0 ≤ q0) (hq1 : 0 ≤ q1) (hq : q0 + q1 = 1)
    (hp0 : 0 < p0) (hp1 : 0 < p1) :
    q0 * log p0 + q1 * log p1 ≤ log (q0 * p0 + q1 * p1) := by
  set s := q0 * p0 + q1 * p1 with hs
  have hspos : 0 < s := by
    rcases eq_or_lt_of_le hq0 with h0 | h0
    · have : q1 = 1 := by linarith
      subst this; rw [hs, ← h0]; simpa using hp1
    · have : 0 ≤ q1 * p1 := mul_nonneg hq1 hp1.le
      have : 0 < q0 * p0 := mul_pos h0 hp0
      linarith
  have e0 : log p0 - log s ≤ p0 / s - 1 := by
    rw [← log_div hp0.ne' hspos.ne']; exact log_le_sub_one_of_pos (div_pos hp0 hspos)
  have e1 : log p1 - log s ≤ p1 / s - 1 := by
    rw [← log_div hp1.ne' hspos.ne']; exact log_le_sub_one_of_pos (div_pos hp1 hspos)
  have key : q0 * (p0 / s - 1) + q1 * (p1 / s - 1) = 0 := by
    have : q0 * (p0 / s - 1) + q1 * (p1 / s - 1) = (q0 * p0 + q1 * p1) / s - (q0 + q1) := by
      field_simp; ring
    rw [this, ← hs, div_self hspos.ne', hq]; ring
  have h0' := mul_le_mul_of_nonneg_left e0 hq0
  have h1' := mul_le_mul_of_nonneg_left e1 hq1
  have : q0 * (log p0 - log s) + q1 * (log p1 - log s) ≤ 0 := by linarith
  have expand : q0 * (log p0 - log s) + q1 * (log p1 - log s) = q0 * log p0 + q1 * log p1 - (q0 + q1) * log s := by
    ring
  rw [expand, hq] at this; linarith

theorem soft_surrogate_ge_loo (q0 q1 p0 p1 r0 r1 : ℝ) (hq0 : 0 ≤ q0) (hq1 : 0 ≤ q1) (hq : q0 + q1 = 1)
    (hp0 : 0 < p0) (hp1 : 0 < p1) (hr0 : 0 < r0) (hr1 : 0 < r1) (hr0' : r0 ≤ 1) (hr1' : r1 ≤ 1) :
    -log (q0 * p0 + q1 * p1) ≤ -(q0 * (log r0 + log p0) + q1 * (log r1 + log p1)) := by
  have hj := jensen_two q0 q1 p0 p1 hq0 hq1 hq hp0 hp1
  have l0 : log r0 ≤ 0 := log_nonpos hr0.le hr0'
  have l1 : log r1 ≤ 0 := log_nonpos hr1.le hr1'
  have m0 : q0 * log r0 ≤ 0 := mul_nonpos_of_nonneg_of_nonpos hq0 l0
  have m1 : q1 * log r1 ≤ 0 := mul_nonpos_of_nonneg_of_nonpos hq1 l1
  nlinarith

/-- Logistic prior `ρ(h = +1) = σ(π)` as in `log_prior` (logits `[π, 0]`). -/
noncomputable def sigma (x : ℝ) : ℝ := 1 / (1 + exp (-x))

theorem sigmoid_pos (x : ℝ) : 0 < sigma x := by
  unfold sigma; have := exp_pos (-x); exact div_pos one_pos (by linarith)

theorem sigmoid_lt_one (x : ℝ) : sigma x < 1 := by
  unfold sigma
  have h : 0 < exp (-x) := exp_pos _
  rw [div_lt_one (by linarith)]; linarith

/-- If all hard responsibilities of a center are on `z = 0` (mean indicator `m = 1`), the stationarity
condition `σ(π) = m` of the prior term has no solution and `σ(π) - m < 0` for every `π`. -/
theorem hard_all_zero_no_stationary (m : ℝ) (hm : m = 1) :
    (∀ x : ℝ, sigma x ≠ m) ∧ (∀ x : ℝ, sigma x - m < 0) := by
  subst hm
  exact ⟨fun x h => (ne_of_lt (sigmoid_lt_one x)) h, fun x => by linarith [sigmoid_lt_one x]⟩

/-- Hard argmax locked on `z = 0`: the posterior log-odds from the other cues is `π + Σ_i Δ_i`
(`Δ_i = log p(c_i|+1) - log p(c_i|-1)`); if `π > Σ_i |Δ_i|` it is positive for every cue configuration. -/
theorem hard_assignment_locked {ι : Type*} (s : Finset ι) (Δ : ι → ℝ) (π : ℝ)
    (h : ∑ i ∈ s, |Δ i| < π) : 0 < π + ∑ i ∈ s, Δ i := by
  have : -(∑ i ∈ s, |Δ i|) ≤ ∑ i ∈ s, Δ i := by
    rw [← Finset.sum_neg_distrib]; exact Finset.sum_le_sum (fun i _ => neg_abs_le (Δ i))
  linarith

end WordEnergy.P19Critic

#print axioms WordEnergy.P19Critic.loo_as_mixture
#print axioms WordEnergy.P19Critic.jensen_two
#print axioms WordEnergy.P19Critic.soft_surrogate_ge_loo
#print axioms WordEnergy.P19Critic.sigmoid_lt_one
#print axioms WordEnergy.P19Critic.hard_all_zero_no_stationary
#print axioms WordEnergy.P19Critic.hard_assignment_locked
