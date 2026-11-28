import WordEnergy.Boltzmann

/-!
# Critic, Pindaan 11 R3 (Ising B warm start): symmetry of the leave-one-out mixture objective

Notation (finite types). Components `Z` (IB: `Fin 2`, z = 0 <-> h = +1), cues `C`, window positions `ι`,
window `x : ι → C`, held-out position `j`. Mixture weights `ρ z` and per-component cue emissions `e z c`.
The leave-one-out predictive of the held-out cue is

`pred ρ e x j = (Σ_z ρ z * Π_i e z (x i)) / (Σ_z ρ z * Π_{i ≠ j} e z (x i))`,

and the IB LOO held-out-cue CE of a window is the mean over `j` of `-log pred` (`per_position_loss`).

* **P1 `pred_perm`.** Relabelling the components by any permutation `σ` leaves `pred` unchanged. For IB,
  `κ ↦ -κ` together with `π ↦ -π` swaps the two components (`t_± = a ± κ`, prior logits `[π, 0]`), so the
  LOO objective satisfies `L(a, κ, π) = L(a, -κ, -π)`; at `π = 0` it is even in `κ`.
  (Consequence, standard calculus and NOT Lean-checked here: any differentiable even function has zero
  derivative at `κ = 0`, so the warm-start point is a stationary point in `κ`; escape is decided by curvature.)
* **P2 `pred_identical`.** If all components share one emission `q` and the weights sum to one, `pred = q (x j)`:
  the LOO CE equals the marginal (selector-off) CE and the co-occurrence gain is exactly zero. This is the
  Pindaan 11 warm-start point (IB1 parameters, `κ = 0`).

Finite real identities only; nothing about JAX, Adam, finite data, sampling or AUC.
-/

open Finset

namespace WordEnergy.IsingBP11Critic

variable {Z C ι : Type*} [Fintype Z] [Fintype ι] [DecidableEq ι]

/-- Leave-one-out predictive of position `j` under a finite mixture. -/
noncomputable def pred (ρ : Z → ℝ) (e : Z → C → ℝ) (x : ι → C) (j : ι) : ℝ :=
  (∑ z, ρ z * ∏ i, e z (x i)) / (∑ z, ρ z * ∏ i ∈ univ.erase j, e z (x i))

/-- **P1.** Component relabelling invariance of the LOO predictive. -/
theorem pred_perm (σ : Equiv.Perm Z) (ρ : Z → ℝ) (e : Z → C → ℝ) (x : ι → C) (j : ι) :
    pred (fun z => ρ (σ z)) (fun z => e (σ z)) x j = pred ρ e x j := by
  unfold pred
  rw [Equiv.sum_comp σ (fun z => ρ z * ∏ i, e z (x i)),
    Equiv.sum_comp σ (fun z => ρ z * ∏ i ∈ univ.erase j, e z (x i))]

/-- **P2.** Identical components: LOO predictive equals the shared emission (zero selector gain). -/
theorem pred_identical (ρ : Z → ℝ) (e : Z → C → ℝ) (q : C → ℝ) (x : ι → C) (j : ι)
    (he : ∀ z, e z = q) (hρ : ∑ z, ρ z = 1) (hden : ∏ i ∈ univ.erase j, q (x i) ≠ 0) :
    pred ρ e x j = q (x j) := by
  unfold pred
  simp only [he]
  rw [← Finset.sum_mul, ← Finset.sum_mul, hρ, one_mul, one_mul,
    ← Finset.mul_prod_erase univ (fun i => q (x i)) (mem_univ j), mul_div_assoc, div_self hden, mul_one]

/-- Non-vacuity of P2 on a concrete two-component, two-position window. -/
example : pred (Z := Fin 2) (ι := Fin 2) (fun _ => (1 : ℝ) / 2) (fun _ c => if c = (0 : Fin 3) then 1 / 2 else 1 / 4)
    (fun i => if i = 0 then (0 : Fin 3) else 1) 0 = 1 / 2 := by
  refine (pred_identical _ _ (fun c => if c = (0 : Fin 3) then (1 : ℝ) / 2 else 1 / 4) _ _ (fun _ => rfl) ?_ ?_).trans ?_
  · simp
  · rw [show (univ : Finset (Fin 2)).erase 0 = {1} by decide]
    simp
  · simp

/-- P1 is not vacuous: with distinct components the swap still leaves the value fixed (a concrete check). -/
example : pred (Z := Fin 2) (ι := Fin 2) (fun z => if z = 0 then (1 : ℝ) / 3 else 2 / 3)
      (fun z (c : Fin 2) => if z = c then (3 : ℝ) / 4 else 1 / 4) (fun _ => (0 : Fin 2)) 0 =
    pred (Z := Fin 2) (ι := Fin 2) (fun z => if Equiv.swap (0 : Fin 2) 1 z = 0 then (1 : ℝ) / 3 else 2 / 3)
      (fun z (c : Fin 2) => if Equiv.swap (0 : Fin 2) 1 z = c then (3 : ℝ) / 4 else 1 / 4) (fun _ => (0 : Fin 2)) 0 :=
  (pred_perm (Equiv.swap (0 : Fin 2) 1) (fun z => if z = 0 then (1 : ℝ) / 3 else 2 / 3)
      (fun z (c : Fin 2) => if z = c then (3 : ℝ) / 4 else 1 / 4) (fun _ => (0 : Fin 2)) 0).symm

end WordEnergy.IsingBP11Critic

#print axioms WordEnergy.IsingBP11Critic.pred_perm
#print axioms WordEnergy.IsingBP11Critic.pred_identical
