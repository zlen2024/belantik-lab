import WordEnergy.Boltzmann

/-!
# Critic, Pindaan 12 R3 (IB2-distill): the a/kappa map, the prior sign, and the exact symmetric point

Source: `notes/SENSE_MECHANISM_GATE_PROTOCOL.md` §12.2–12.3; code `scripts/run_ising_b_distill.py::distilled_params`,
`word_energy/ising_selector_b.py::comp_t, log_prior`.

* **Q1 `reparam`** (exact identity, any real module `M`, e.g. `Fin 6 → ℝ`). The map
  `(t0, t1) ↦ (a, κ) = ((t0 + t1)/2, (t0 − t1)/2)` is a linear equivalence `M × M ≃ M × M` whose inverse is
  `(a, κ) ↦ (a + κ, a − κ)`. Hence for ANY emission function `F : M → X`, `F (a + κ) = F t0` and `F (a − κ) = F t1`
  (`emission_preserved`): with `z = 0 ↔ h = +1` (`comp_t` stacks `[a + κ, a − κ]`), IB2d's initial component emissions are
  exactly the fitted ones (up to floating point).
* **Q2 `prior_sign`.** With IB log-prior logits `[π, 0]` and `π = π₀ − π₁`, the IB prior of `z = 0` equals the teacher's
  `softmax(π₀, π₁)₀`. So the sign convention `pi = pi_B0 − pi_B1` matches `z = 0 ↔ h = +1`.
* **Q3 `symmetric_posterior`.** At the exact symmetric point (`κ = 0`, `π = 0`) both components carry the same window score `S`,
  so the selector posterior is exactly `1/2` for every window. Any AUC above `.5` at the IB2d0 init therefore comes from the
  `.01` κ draw (not from the codes alone); conversely the information that the κ draw "reveals" must already be present in
  the codes and `a`, i.e. in teacher-derived parameters.

Finite real identities only. Nothing about JAX, Adam, curvature, finite data, sampling, AUC or the distill optimum.
-/

namespace WordEnergy.IsingBP12Critic

variable {M : Type*} [AddCommGroup M] [Module ℝ M]

/-- The Pindaan 12 map (t0, t1) ↦ (a, κ), as a linear equivalence. -/
noncomputable def reparam : (M × M) ≃ₗ[ℝ] (M × M) where
  toFun p := ((1/2 : ℝ) • (p.1 + p.2), (1/2 : ℝ) • (p.1 - p.2))
  invFun q := (q.1 + q.2, q.1 - q.2)
  map_add' p q := by
    ext <;> simp only [Prod.fst_add, Prod.snd_add] <;> module
  map_smul' c p := by
    ext <;> simp only [Prod.smul_fst, Prod.smul_snd, RingHom.id_apply] <;> module
  left_inv p := by
    obtain ⟨t0, t1⟩ := p
    ext
    · simp only
      rw [← smul_add]
      have : t0 + t1 + (t0 - t1) = (2 : ℝ) • t0 := by rw [two_smul]; abel
      rw [this, smul_smul]; norm_num
    · simp only
      rw [← smul_sub]
      have : t0 + t1 - (t0 - t1) = (2 : ℝ) • t1 := by rw [two_smul]; abel
      rw [this, smul_smul]; norm_num
  right_inv q := by
    obtain ⟨a, k⟩ := q
    ext
    · simp only
      have : a + k + (a - k) = (2 : ℝ) • a := by rw [two_smul]; abel
      rw [this, smul_smul]; norm_num
    · simp only
      have : a + k - (a - k) = (2 : ℝ) • k := by rw [two_smul]; abel
      rw [this, smul_smul]; norm_num

/-- **Q1.** a + κ = t0 and a − κ = t1, so every emission function is preserved component by component. -/
theorem emission_preserved {X : Type*} (F : M → X) (t0 t1 : M) :
    F ((reparam (t0, t1)).1 + (reparam (t0, t1)).2) = F t0 ∧
    F ((reparam (t0, t1)).1 - (reparam (t0, t1)).2) = F t1 := by
  have h1 : (reparam (t0, t1)).1 + (reparam (t0, t1)).2 = t0 := by
    show (1/2 : ℝ) • (t0 + t1) + (1/2 : ℝ) • (t0 - t1) = t0
    module
  have h2 : (reparam (t0, t1)).1 - (reparam (t0, t1)).2 = t1 := by
    show (1/2 : ℝ) • (t0 + t1) - (1/2 : ℝ) • (t0 - t1) = t1
    module
  rw [h1, h2]; exact ⟨rfl, rfl⟩

/-- **Q2.** IB prior of z = 0 with logits [π₀ − π₁, 0] equals the teacher softmax(π₀, π₁)₀. -/
theorem prior_sign (p0 p1 : ℝ) :
    Real.exp (p0 - p1) / (Real.exp (p0 - p1) + Real.exp 0) = Real.exp p0 / (Real.exp p0 + Real.exp p1) := by
  have h1 : 0 < Real.exp p1 := Real.exp_pos p1
  have hs : Real.exp (p0 - p1) = Real.exp p0 / Real.exp p1 := Real.exp_sub p0 p1
  rw [hs, Real.exp_zero]
  have hne : Real.exp p1 ≠ 0 := ne_of_gt h1
  have hden : Real.exp p0 + Real.exp p1 ≠ 0 := by positivity
  field_simp

/-- **Q3.** Equal component scores ⇒ selector posterior exactly 1/2. -/
theorem symmetric_posterior (S : ℝ) : Real.exp S / (Real.exp S + Real.exp S) = 1 / 2 := by
  have h : 0 < Real.exp S := Real.exp_pos S
  field_simp
  ring

/-- Non-vacuity: a concrete instance of Q1 on ℝ (t0 = 3, t1 = 1 gives a = 2, κ = 1). -/
example : (reparam (M := ℝ) (3, 1)) = (2, 1) := by
  show ((1/2 : ℝ) • ((3 : ℝ) + 1), (1/2 : ℝ) • ((3 : ℝ) - 1)) = ((2 : ℝ), (1 : ℝ))
  norm_num

end WordEnergy.IsingBP12Critic
