import WordEnergy.Boltzmann

/-!
# Critic, Pindaan 10 R3 (Ising B): capacity statements for the Ising-code cue emission

Notation (finite types). `U` leaf states (Ising6: 64), `C` cues (V = 300), `Fin d` leaf spins.
Unnormalised emission weight of cue `c` under leaf field `t`:
`num c = Σ_u g c u * w u` with `g c u = exp(b_c) q_c(u) ≥ 0` and `w u = exp(t·u) > 0`;
`p(c | t) = num c / Σ_c' num c'`. This is exactly IB's
`softmax_c (b_c + logsumexp_u [log q_c(u) + t·u])`.

* **C1 `topic_mixture`, `mix_weights_sum`, `mix_weights_nonneg`.** `p(c|t) = Σ_u π_t(u) · P(c|u)`
  with `P(c|u) = g c u / G u`, `G u = Σ_c g c u` and `π_t(u) = G u w u / Σ_v G v w v`, a
  probability vector. `P` does not depend on the center: every IB emission (every center, both
  selector values) is a convex combination of the same `|U|` topic distributions, and only the
  mixing weights depend on `t` (through `w`).
* **C2 `field_lipschitz`, `free_energy_lipschitz`, `selector_score_gap`.** If `|s u i| ≤ 1`, the
  leaf free energy `F(t) = log Σ_u q u exp(Σ_i t_i s_{u,i})` is 1-Lipschitz in `ℓ₁`; hence the
  selector can move a cue score by at most `|F(a+κ) − F(a−κ)| ≤ 2 Σ_i |κ_i|`.
* **C3 `identical_codes_ratio`.** If two cues have proportional weights (`q_c = q_c'`), their
  emission ratio equals the proportionality constant for every field: the selector cannot split them.

Finite real identities/inequalities only; nothing about JAX, Adam, data or sampling.
-/

open Finset

namespace WordEnergy.IsingBCritic

variable {U C : Type*} [Fintype U] [Fintype C]

/-- **C1.** Emission = mixture of center-independent topics `P(c|u)` with weights `π_t(u)`. -/
theorem topic_mixture (g : C → U → ℝ) (w : U → ℝ) (hG : ∀ u, ∑ c', g c' u ≠ 0) (c : C) :
    (∑ u, g c u * w u) / (∑ c', ∑ u, g c' u * w u) =
      ∑ u, ((∑ c', g c' u) * w u / ∑ v, (∑ c', g c' v) * w v) * (g c u / ∑ c', g c' u) := by
  have hZ : ∑ c', ∑ u, g c' u * w u = ∑ v, (∑ c', g c' v) * w v := by
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl (fun v _ => ?_)
    rw [Finset.sum_mul]
  rw [hZ]
  have hterm : ∀ u, ((∑ c', g c' u) * w u / ∑ v, (∑ c', g c' v) * w v) * (g c u / ∑ c', g c' u) =
      g c u * w u * (∑ v, (∑ c', g c' v) * w v)⁻¹ := by
    intro u
    have h := hG u
    simp only [div_eq_mul_inv]
    field_simp
  simp_rw [hterm]
  rw [div_eq_mul_inv, Finset.sum_mul]

/-- **C1 (weights).** The mixing weights sum to one when the partition is nonzero. -/
theorem mix_weights_sum (g : C → U → ℝ) (w : U → ℝ) (hZ : ∑ v, (∑ c', g c' v) * w v ≠ 0) :
    ∑ u, (∑ c', g c' u) * w u / ∑ v, (∑ c', g c' v) * w v = 1 := by
  simp only [div_eq_mul_inv]
  rw [← Finset.sum_mul, mul_inv_cancel₀ hZ]

/-- **C1 (weights).** Nonnegative for nonnegative codes and positive Boltzmann factors. -/
theorem mix_weights_nonneg (g : C → U → ℝ) (w : U → ℝ) (hg : ∀ c u, 0 ≤ g c u) (hw : ∀ u, 0 < w u)
    (u : U) : 0 ≤ (∑ c', g c' u) * w u / ∑ v, (∑ c', g c' v) * w v := by
  apply div_nonneg
  · exact mul_nonneg (Finset.sum_nonneg (fun c' _ => hg c' u)) (hw u).le
  · exact Finset.sum_nonneg (fun v _ => mul_nonneg (Finset.sum_nonneg (fun c' _ => hg c' v)) (hw v).le)

variable {d : ℕ}

/-- **C2 (multiplicative).** Changing the leaf field from `t'` to `t` multiplies the partition by
at most `exp ‖t − t'‖₁`, when spin values satisfy `|s u i| ≤ 1`. -/
theorem field_lipschitz (q : U → ℝ) (hq : ∀ u, 0 ≤ q u) (s : U → Fin d → ℝ) (hs : ∀ u i, |s u i| ≤ 1)
    (t t' : Fin d → ℝ) :
    ∑ u, q u * Real.exp (∑ i, t i * s u i) ≤
      Real.exp (∑ i, |t i - t' i|) * ∑ u, q u * Real.exp (∑ i, t' i * s u i) := by
  rw [Finset.mul_sum]
  apply Finset.sum_le_sum
  intro u _
  have key : ∑ i, t i * s u i ≤ ∑ i, |t i - t' i| + ∑ i, t' i * s u i := by
    rw [← Finset.sum_add_distrib]
    apply Finset.sum_le_sum
    intro i _
    have h1 : (t i - t' i) * s u i ≤ |t i - t' i| := by
      calc (t i - t' i) * s u i ≤ |(t i - t' i) * s u i| := le_abs_self _
        _ = |t i - t' i| * |s u i| := abs_mul _ _
        _ ≤ |t i - t' i| * 1 := mul_le_mul_of_nonneg_left (hs u i) (abs_nonneg _)
        _ = |t i - t' i| := mul_one _
    nlinarith [h1]
  calc q u * Real.exp (∑ i, t i * s u i)
      ≤ q u * Real.exp (∑ i, |t i - t' i| + ∑ i, t' i * s u i) :=
        mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr key) (hq u)
    _ = Real.exp (∑ i, |t i - t' i|) * (q u * Real.exp (∑ i, t' i * s u i)) := by
        rw [Real.exp_add]; ring

/-- **C2 (log form).** The leaf free energy is 1-Lipschitz in `ℓ₁`. -/
theorem free_energy_lipschitz (q : U → ℝ) (hq : ∀ u, 0 ≤ q u) (s : U → Fin d → ℝ)
    (hs : ∀ u i, |s u i| ≤ 1) (t t' : Fin d → ℝ)
    (hpos : 0 < ∑ u, q u * Real.exp (∑ i, t i * s u i))
    (hpos' : 0 < ∑ u, q u * Real.exp (∑ i, t' i * s u i)) :
    Real.log (∑ u, q u * Real.exp (∑ i, t i * s u i)) -
      Real.log (∑ u, q u * Real.exp (∑ i, t' i * s u i)) ≤ ∑ i, |t i - t' i| := by
  have h := Real.log_le_log hpos (field_lipschitz q hq s hs t t')
  rw [Real.log_mul (Real.exp_pos _).ne' hpos'.ne', Real.log_exp] at h
  linarith

/-- **C2 (selector).** With `t± = a ± κ`, the selector moves a cue's free-energy score by at most
`2 ‖κ‖₁`. -/
theorem selector_score_gap (q : U → ℝ) (hq : ∀ u, 0 ≤ q u) (s : U → Fin d → ℝ)
    (hs : ∀ u i, |s u i| ≤ 1) (a κ : Fin d → ℝ)
    (hp : 0 < ∑ u, q u * Real.exp (∑ i, (a i + κ i) * s u i))
    (hm : 0 < ∑ u, q u * Real.exp (∑ i, (a i - κ i) * s u i)) :
    |Real.log (∑ u, q u * Real.exp (∑ i, (a i + κ i) * s u i)) -
      Real.log (∑ u, q u * Real.exp (∑ i, (a i - κ i) * s u i))| ≤ 2 * ∑ i, |κ i| := by
  have e1 : ∑ i, |(a i + κ i) - (a i - κ i)| = 2 * ∑ i, |κ i| := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl (fun i _ => ?_)
    rw [show (a i + κ i) - (a i - κ i) = 2 * κ i by ring, abs_mul]
    norm_num
  have e2 : ∑ i, |(a i - κ i) - (a i + κ i)| = 2 * ∑ i, |κ i| := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl (fun i _ => ?_)
    rw [show (a i - κ i) - (a i + κ i) = 2 * (-κ i) by ring, abs_mul, abs_neg]
    norm_num
  have h1 := free_energy_lipschitz q hq s hs (fun i => a i + κ i) (fun i => a i - κ i) hp hm
  have h2 := free_energy_lipschitz q hq s hs (fun i => a i - κ i) (fun i => a i + κ i) hm hp
  rw [e1] at h1
  rw [e2] at h2
  rw [abs_le]
  constructor <;> linarith

/-- **C3.** Cues with proportional code weights keep a fixed emission ratio under every field. -/
theorem identical_codes_ratio (g : C → U → ℝ) (w : U → ℝ) (c c' : C) (lam : ℝ)
    (hprop : ∀ u, g c u = lam * g c' u) (hZ : ∑ c'', ∑ u, g c'' u * w u ≠ 0)
    (hc' : ∑ u, g c' u * w u ≠ 0) :
    ((∑ u, g c u * w u) / ∑ c'', ∑ u, g c'' u * w u) /
      ((∑ u, g c' u * w u) / ∑ c'', ∑ u, g c'' u * w u) = lam := by
  have hnum : ∑ u, g c u * w u = lam * ∑ u, g c' u * w u := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl (fun u _ => ?_)
    rw [hprop u]; ring
  rw [hnum]
  field_simp

/-! Non-vacuity checks. -/

/-- C2 is attained: one spin, point mass on `s = +1`, fields `t = 1`, `t' = 0`; gap = `|1 − 0|`. -/
example : (∑ _u : Fin 1, (1 : ℝ) * Real.exp (∑ _i : Fin 1, (1 : ℝ) * 1)) =
    Real.exp (∑ _i : Fin 1, |(1 : ℝ) - 0|) * ∑ _u : Fin 1, (1 : ℝ) * Real.exp (∑ _i : Fin 1, (0 : ℝ) * 1) := by
  simp

/-- C1 weights sum to one on a two-state, two-cue instance with nonzero partition. -/
example : ∑ u : Fin 2, (∑ c' : Fin 2, (fun (_ : Fin 2) (_ : Fin 2) => (1 : ℝ)) c' u) * (fun _ => (2 : ℝ)) u /
    ∑ v : Fin 2, (∑ c' : Fin 2, (fun (_ : Fin 2) (_ : Fin 2) => (1 : ℝ)) c' v) * (fun _ => (2 : ℝ)) v = 1 :=
  mix_weights_sum _ _ (by norm_num)

end WordEnergy.IsingBCritic

#print axioms WordEnergy.IsingBCritic.topic_mixture
#print axioms WordEnergy.IsingBCritic.mix_weights_sum
#print axioms WordEnergy.IsingBCritic.mix_weights_nonneg
#print axioms WordEnergy.IsingBCritic.field_lipschitz
#print axioms WordEnergy.IsingBCritic.free_energy_lipschitz
#print axioms WordEnergy.IsingBCritic.selector_score_gap
#print axioms WordEnergy.IsingBCritic.identical_codes_ratio
