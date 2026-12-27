import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.FinCases

/-! Critic checks for sim9_v1: pooled rule (sim.py `pooled_exact`, distill.py `exact_delta`)
against the host lookup (lut.py `lut_exact`). Real arithmetic only: nothing about training,
sampling, rounding or hardware. `u b` = log R of wheel b, `f0` = K = 0 hub field,
`G` = response of the coupled chain when every hub gets the same evidence. -/

noncomputable def sig (x : ℝ) : ℝ := Real.exp x / (1 + Real.exp x)
noncomputable def logit (p : ℝ) : ℝ := Real.log p - Real.log (1 - p)

theorem logit_sig (x : ℝ) : logit (sig x) = x := by
  have h : 0 < 1 + Real.exp x := by positivity
  have h1 : 1 - sig x = 1 / (1 + Real.exp x) := by unfold sig; field_simp; ring
  unfold logit
  rw [h1]
  unfold sig
  rw [Real.log_div (Real.exp_pos x).ne' h.ne', Real.log_div one_ne_zero h.ne', Real.log_exp,
    Real.log_one]
  ring

/-- mean over hubs of the uncoupled probability -/
noncomputable def meanP {M : ℕ} (f0 : ℝ) (u : Fin M → ℝ) : ℝ := (∑ b, sig (u b + f0)) / M
/-- lut.py: P = G (logit (K = 0 hub mean) - f0) -/
noncomputable def lutP {M : ℕ} (G : ℝ → ℝ) (f0 : ℝ) (u : Fin M → ℝ) : ℝ := G (logit (meanP f0 u) - f0)
/-- the pooled increment: one scalar error times a direction `q` = (on - off) moments -/
def pooled {D : ℕ} (P y : ℝ) (q : Fin D → ℝ) : Fin D → ℝ := fun i => -(P - y) * q i

/-- Equal evidence in every hub: the lookup returns the chain response. `chain` is any response
function; `G` is by definition its diagonal. -/
theorem lut_eq_chain_of_equal_evidence {M : ℕ} (hM : 0 < M) (chain : (Fin M → ℝ) → ℝ)
    (f0 v : ℝ) : lutP (fun t => chain fun _ => t) f0 (fun _ : Fin M => v) = chain fun _ => v := by
  have hm : (M : ℝ) ≠ 0 := by exact_mod_cast hM.ne'
  have : meanP f0 (fun _ : Fin M => v) = sig (v + f0) := by
    unfold meanP; simp; field_simp
  unfold lutP
  rw [this, logit_sig]
  simp

/-- Same pair, same `q`: whatever the evidence, the two pooled increments differ only by the
scalar difference of the hub readings. -/
theorem pooled_diff {D : ℕ} (P P' y : ℝ) (q : Fin D → ℝ) (i : Fin D) :
    pooled P y q i - pooled P' y q i = -(P - P') * q i := by unfold pooled; ring

/-- Away from equal evidence the lookup need not match: two hubs, chain = plain K = 0 mean of a
response that is not a function of `meanP`. Example: chain u = u 0. -/
theorem lut_ne_chain_in_general :
    ∃ (chain : (Fin 2 → ℝ) → ℝ) (f0 : ℝ) (u : Fin 2 → ℝ),
      lutP (fun t => chain fun _ => t) f0 u ≠ chain u := by
  refine ⟨fun u => u 0, 0, ![0, 1], ?_⟩
  intro h
  have hs : meanP 0 ![(0 : ℝ), 1] = sig 0 := by
    have h' : logit (meanP 0 ![(0 : ℝ), 1]) = 0 := by simpa [lutP] using h
    have hp : 0 < sig 0 ∧ sig 0 < 1 := by unfold sig; norm_num
    have hq : 0 < sig 1 ∧ sig 1 < 1 := by
      have := Real.exp_pos 1
      unfold sig; constructor
      · positivity
      · rw [div_lt_one (by positivity)]; linarith
    have e : meanP 0 ![(0 : ℝ), 1] = (sig 0 + sig 1) / 2 := by simp [meanP, Fin.sum_univ_two]
    have a : 0 < meanP 0 ![(0 : ℝ), 1] := by rw [e]; linarith [hp.1, hq.1]
    have b : 0 < 1 - meanP 0 ![(0 : ℝ), 1] := by rw [e]; linarith [hp.2, hq.2]
    have c : Real.log (meanP 0 ![(0 : ℝ), 1]) = Real.log (1 - meanP 0 ![(0 : ℝ), 1]) := by
      unfold logit at h'; linarith
    have := Real.log_injOn_pos (Set.mem_Ioi.2 a) (Set.mem_Ioi.2 b) c
    have s0 : sig 0 = 1 / 2 := by unfold sig; norm_num
    rw [s0]; linarith
  have e : meanP 0 ![(0 : ℝ), 1] = (sig 0 + sig 1) / 2 := by simp [meanP, Fin.sum_univ_two]
  have h1 : sig 1 = sig 0 := by rw [e] at hs; linarith
  have := congrArg logit h1
  rw [logit_sig, logit_sig] at this
  norm_num at this

/-- K = 0 ceiling: one wheel of three rim spins with τ = tanh J cannot give
P(hub) = R / (R + 5) above (1 + τ)^3 / ((1 + τ)^3 + 5). -/
theorem no_chain_ceiling (τ : ℝ) (x : Fin 3 → ℝ) (h0 : 0 < τ) (h1 : τ < 1) (hx : ∀ i, |x i| < 1) :
    (∏ i, (1 + τ * x i)) / ((∏ i, (1 + τ * x i)) + 5) < (1 + τ) ^ 3 / ((1 + τ) ^ 3 + 5) := by
  have p : ∀ i, 0 < 1 + τ * x i := fun i => by
    have := (abs_lt.1 (hx i)).1; nlinarith
  have q : ∀ i, 1 + τ * x i < 1 + τ := fun i => by
    have := (abs_lt.1 (hx i)).2; nlinarith
  have hP : 0 < ∏ i, (1 + τ * x i) := Finset.prod_pos fun i _ => p i
  have hl : ∏ i, (1 + τ * x i) < (1 + τ) ^ 3 := by
    have := mul_lt_mul'' (mul_lt_mul'' (q 0) (q 1) (p 0).le (p 1).le) (q 2)
      (mul_pos (p 0) (p 1)).le (p 2).le
    rw [Fin.prod_univ_three]
    calc _ < (1 + τ) * (1 + τ) * (1 + τ) := this
      _ = (1 + τ) ^ 3 := by ring
  rw [div_lt_div_iff₀ (by linarith) (by positivity)]
  nlinarith

#print axioms logit_sig
#print axioms lut_eq_chain_of_equal_evidence
#print axioms pooled_diff
#print axioms lut_ne_chain_in_general
#print axioms no_chain_ceiling
