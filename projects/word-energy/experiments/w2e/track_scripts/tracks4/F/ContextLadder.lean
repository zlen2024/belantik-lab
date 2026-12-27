import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.Complex.Trigonometric
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

namespace WordEnergy.ContextLadder
open scoped BigOperators

/-- Spin value of a hub. -/
def sp (b : Bool) : ℝ := if b then 1 else -1

/-- Wheel likelihood ratio, exactly plan section 1. -/
noncomputable def R {c : ℕ} (J : ℝ) (h x : Fin c → ℝ) : ℝ :=
  ∏ i, (1 + Real.tanh J * Real.tanh (h i) * x i)

/-- Hub partition function on a finite hub type `V` with couplings `K` on edge set `E`. -/
noncomputable def Z {V : Type*} [Fintype V] [DecidableEq V]
    (E : Finset (V × V)) (K : ℝ) (u : V → ℝ) : ℝ :=
  ∑ y : V → Bool, Real.exp ((∑ b, if y b then u b else 0) + K * ∑ e ∈ E, sp (y e.1) * sp (y e.2))

/-- Interleaved ladder edges: rail `a_b - d_b` and `d_b - a_{b+1}`; `inl b = a_b`, `inr b = d_b`. -/
def ladderEdges (M : ℕ) : Finset ((Fin M ⊕ Fin M) × (Fin M ⊕ Fin M)) :=
  (Finset.univ.image fun b : Fin M => (Sum.inl b, Sum.inr b)) ∪
  ((Finset.univ.filter fun p : Fin M × Fin M => p.1.val + 1 = p.2.val).image
    fun p => (Sum.inr p.1, Sum.inl p.2))

/-- Hub fields: context hubs read `(h_w, tanh g_c)`, candidate hubs read `(h_w, t)`. -/
noncomputable def field {M c : ℕ} (J f : ℝ) (h g t : Fin M → Fin c → ℝ) : Fin M ⊕ Fin M → ℝ
  | .inl b => f + Real.log (R J (h b) fun i => Real.tanh (g b i))
  | .inr b => f + Real.log (R J (h b) (t b))

/-- Reference fields: same context hubs, `R(d_b)=1`. -/
noncomputable def fieldRef {M c : ℕ} (J f : ℝ) (h g : Fin M → Fin c → ℝ) : Fin M ⊕ Fin M → ℝ
  | .inl b => f + Real.log (R J (h b) fun i => Real.tanh (g b i))
  | .inr _ => f

/-- `E_{w|c}(t)` of the plan. -/
noncomputable def energy {M c : ℕ} (J f K : ℝ) (h g t : Fin M → Fin c → ℝ) : ℝ :=
  -(Real.log (Z (ladderEdges M) K (field J f h g t)) -
    Real.log (Z (ladderEdges M) K (fieldRef J f h g)))

theorem Z_zero {V : Type*} [Fintype V] [DecidableEq V] (E : Finset (V × V)) (u : V → ℝ) :
    Z E 0 u = ∏ b, (1 + Real.exp (u b)) := by
  have h := (Finset.prod_univ_sum (fun _ : V => (Finset.univ : Finset Bool))
    (fun b s => Real.exp (if s then u b else 0)))
  simp only [Fintype.piFinset_univ, Fintype.sum_bool] at h
  simp only [Z, zero_mul, add_zero, Real.exp_sum]
  rw [← h]
  exact Finset.prod_congr rfl fun b _ => by simp [add_comm]

theorem energy_K0 {M c : ℕ} (J f : ℝ) (h g t : Fin M → Fin c → ℝ) :
    energy J f 0 h g t = -∑ b, (Real.log (1 + Real.exp (f + Real.log (R J (h b) (t b)))) -
      Real.log (1 + Real.exp f)) := by
  have p : ∀ x : ℝ, 1 + Real.exp x ≠ 0 := fun x => by positivity
  simp only [energy, Z_zero, Fintype.prod_sum_type, field, fieldRef]
  rw [Real.log_mul (Finset.prod_ne_zero_iff.2 fun _ _ => p _) (Finset.prod_ne_zero_iff.2 fun _ _ => p _),
    Real.log_mul (Finset.prod_ne_zero_iff.2 fun _ _ => p _) (Finset.prod_ne_zero_iff.2 fun _ _ => p _),
    Real.log_prod (fun _ _ => p _), Real.log_prod (fun _ _ => p _), Real.log_prod (fun _ _ => p _),
    Finset.sum_sub_distrib]
  ring

/-- T1. At `K = 0` the ladder landscape is the same for every pair of contexts. -/
theorem ladder_K0_context_free {M c : ℕ} (J f : ℝ) (h g g' t : Fin M → Fin c → ℝ) :
    energy J f 0 h g t = energy J f 0 h g' t := by rw [energy_K0, energy_K0]

/-- Natural parameters. -/
noncomputable def eta (J h : ℝ) : ℝ :=
  Real.log ((1 + Real.tanh J * Real.tanh h) / (1 - Real.tanh J * Real.tanh h)) / 2
noncomputable def kappa (J h : ℝ) : ℝ := Real.log (1 - (Real.tanh J * Real.tanh h) ^ 2) / 2

theorem abs_x_lt (J h : ℝ) : |Real.tanh J * Real.tanh h| < 1 := by
  rw [abs_mul]
  exact mul_lt_one_of_nonneg_of_lt_one_left (abs_nonneg _) (Real.abs_tanh_lt_one J)
    (Real.abs_tanh_lt_one h).le

theorem log_term (J h t : ℝ) (ht : t = 1 ∨ t = -1) :
    Real.log (1 + Real.tanh J * Real.tanh h * t) = eta J h * t + kappa J h := by
  obtain ⟨l, r⟩ := abs_lt.1 (abs_x_lt J h)
  unfold eta kappa
  set x := Real.tanh J * Real.tanh h
  have a : 1 + x ≠ 0 := by linarith
  have b : 1 - x ≠ 0 := by linarith
  have e : 1 - x ^ 2 = (1 + x) * (1 - x) := by ring
  rw [e, Real.log_div a b, Real.log_mul a b]
  rcases ht with rfl | rfl
  · rw [mul_one]; ring
  · rw [show 1 + x * -1 = 1 - x by ring]; ring

theorem log_R {c : ℕ} (J : ℝ) (h t : Fin c → ℝ) (ht : ∀ i, t i = 1 ∨ t i = -1) :
    Real.log (R J h t) = ∑ i, eta J (h i) * t i + ∑ i, kappa J (h i) := by
  unfold R
  rw [Real.log_prod, ← Finset.sum_add_distrib]
  · exact Finset.sum_congr rfl fun i _ => log_term J (h i) (t i) (ht i)
  · intro i _
    obtain ⟨l, r⟩ := abs_lt.1 (abs_x_lt J (h i))
    rcases ht i with e | e <;> rw [e] <;> [skip; skip] <;> intro q <;> linarith

/-- Same-t same-hub model: word and context wheels both read the same `t` through the same hubs.
Any hub graph, any `K`, `f` may differ between hubs. -/
noncomputable def sameHub {V : Type*} [Fintype V] [DecidableEq V] {c : ℕ} (E : Finset (V × V))
    (J K : ℝ) (f : V → ℝ) (hw hc t : V → Fin c → ℝ) : ℝ :=
  Real.log (Z E K fun b => f b + Real.log (R J (hw b) (t b)) + Real.log (R J (hc b) (t b)))

/-- One function of natural parameters only. -/
noncomputable def F {V : Type*} [Fintype V] [DecidableEq V] {c : ℕ} (E : Finset (V × V))
    (K : ℝ) (f : V → ℝ) (et : V → Fin c → ℝ) (ka : V → ℝ) (t : V → Fin c → ℝ) : ℝ :=
  Real.log (Z E K fun b => f b + (∑ i, et b i * t b i + ka b))

/-- T2. The same-hub model is `F` at the SUM of the natural parameters. -/
theorem sameHub_eq_add {V : Type*} [Fintype V] [DecidableEq V] {c : ℕ} (E : Finset (V × V))
    (J K : ℝ) (f : V → ℝ) (hw hc t : V → Fin c → ℝ) (ht : ∀ b i, t b i = 1 ∨ t b i = -1) :
    sameHub E J K f hw hc t =
      F E K f (fun b i => eta J (hw b i) + eta J (hc b i))
        (fun b => ∑ i, kappa J (hw b i) + ∑ i, kappa J (hc b i)) t := by
  unfold sameHub F
  congr 2
  funext b
  rw [log_R J _ _ (ht b), log_R J _ _ (ht b)]
  simp only [add_mul, Finset.sum_add_distrib]
  ring

/-- T3. Two hubs (one context hub, activation `A`; one candidate hub, activation `D`).
The context changes the evidence ratio iff `K ≠ 0`. -/
noncomputable def Z2 (K A D : ℝ) : ℝ :=
  A * D * Real.exp K + A * Real.exp (-K) + D * Real.exp (-K) + Real.exp K

theorem two_hub_iff (K A A' D : ℝ) (hA : 0 < A) (hA' : 0 < A') (hne : A ≠ A') (hD : D ≠ 1) :
    Z2 K A D / Z2 K A 1 = Z2 K A' D / Z2 K A' 1 ↔ K = 0 := by
  have p : ∀ x : ℝ, 0 < x → Z2 K x 1 ≠ 0 := fun x hx => by unfold Z2; positivity
  rw [div_eq_div_iff (p A hA) (p A' hA')]
  have key : Z2 K A D * Z2 K A' 1 - Z2 K A' D * Z2 K A 1 =
      (A - A') * (D - 1) * (Real.exp K ^ 2 - Real.exp (-K) ^ 2) := by unfold Z2; ring
  constructor
  · intro h
    have z : (A - A') * (D - 1) * (Real.exp K ^ 2 - Real.exp (-K) ^ 2) = 0 := by
      rw [← key, h, sub_self]
    have q := (mul_eq_zero.1 z).resolve_left (mul_ne_zero (sub_ne_zero.2 hne) (sub_ne_zero.2 hD))
    have s : Real.exp K = Real.exp (-K) :=
      (pow_left_inj₀ (Real.exp_pos _).le (Real.exp_pos _).le two_ne_zero).1 (sub_eq_zero.1 q)
    have := Real.exp_injective s
    linarith
  · rintro rfl
    apply sub_eq_zero.1
    rw [key]; simp

/-- T4. One shared hub at `K = 0` already has a word-context interaction: log-evidence is NOT additive
in the two evidences `x`, `y` unless one is zero. So adding natural parameters is not adding scores. -/
theorem shared_hub_interaction (f x y : ℝ) :
    Real.log (1 + Real.exp (f + x + y)) - Real.log (1 + Real.exp (f + x)) =
      Real.log (1 + Real.exp (f + y)) - Real.log (1 + Real.exp f) ↔ x = 0 ∨ y = 0 := by
  have p : ∀ z : ℝ, 0 < 1 + Real.exp z := fun z => by positivity
  rw [← Real.log_div (p _).ne' (p _).ne', ← Real.log_div (p _).ne' (p _).ne',
    Real.log_injOn_pos.eq_iff (Set.mem_Ioi.2 (div_pos (p _) (p _)))
      (Set.mem_Ioi.2 (div_pos (p _) (p _))), div_eq_div_iff (p _).ne' (p _).ne']
  rw [Real.exp_add, Real.exp_add]
  have key : (1 + Real.exp f * Real.exp x * Real.exp y) * (1 + Real.exp f) -
      (1 + Real.exp (f + y)) * (1 + Real.exp f * Real.exp x) =
      Real.exp f * ((Real.exp x - 1) * (Real.exp y - 1)) := by rw [Real.exp_add]; ring
  rw [← sub_eq_zero, key]
  simp [Real.exp_ne_zero, sub_eq_zero]

/-- T5. Shared hub at `K = 0`: the evidence is a sum over hubs, so evidence in hub `b` cannot change
what hub `b' ≠ b` says about the candidate. `a` = context evidence, `d` = candidate evidence. -/
theorem shared_K0_blockwise {V : Type*} [Fintype V] [DecidableEq V] (E : Finset (V × V))
    (f a d : V → ℝ) :
    Real.log (Z E 0 fun b => f b + a b + d b) - Real.log (Z E 0 fun b => f b + a b) =
      ∑ b, (Real.log (1 + Real.exp (f b + a b + d b)) - Real.log (1 + Real.exp (f b + a b))) := by
  have p : ∀ x : ℝ, 1 + Real.exp x ≠ 0 := fun x => by positivity
  rw [Z_zero, Z_zero, Real.log_prod (fun _ _ => p _), Real.log_prod (fun _ _ => p _),
    Finset.sum_sub_distrib]

/-- Consequence: if two contexts agree on every hub where the candidate has evidence, they give the
candidate the same score. -/
theorem shared_K0_blind {V : Type*} [Fintype V] [DecidableEq V] (E : Finset (V × V))
    (f a a' d : V → ℝ) (h : ∀ b, d b ≠ 0 → a b = a' b) :
    Real.log (Z E 0 fun b => f b + a b + d b) - Real.log (Z E 0 fun b => f b + a b) =
    Real.log (Z E 0 fun b => f b + a' b + d b) - Real.log (Z E 0 fun b => f b + a' b) := by
  rw [shared_K0_blockwise, shared_K0_blockwise]
  refine Finset.sum_congr rfl fun b _ => ?_
  by_cases q : d b = 0
  · simp [q]
  · rw [h b q]

end WordEnergy.ContextLadder
#print axioms WordEnergy.ContextLadder.ladder_K0_context_free
#print axioms WordEnergy.ContextLadder.sameHub_eq_add
#print axioms WordEnergy.ContextLadder.two_hub_iff
#print axioms WordEnergy.ContextLadder.shared_hub_interaction
#print axioms WordEnergy.ContextLadder.shared_K0_blind
