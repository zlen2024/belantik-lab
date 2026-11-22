import WordEnergy.Boltzmann

/-!
# Pseudoword V3 critic: three finite claims (scratch, not part of the frozen protocol)

C1 (oracle invariance). If every same-origin score is strictly above every different-origin score,
   the Mann–Whitney count (ties ½) equals |S|·|D|, i.e. AUC = 1, for ANY class sizes, hence any prevalence.

C2 (mixture decomposition). The Mann–Whitney numerator over a disjoint union of same-pair sets is the sum
   of the numerators, so AUC(S₁ ∪ S₂, D)·|S₁ ∪ S₂| = AUC(S₁,D)|S₁| + AUC(S₂,D)|S₂|. With mixture weight
   w and AUCs in [0,1], |w·A₁ + (1−w)·A₂ − A₁| ≤ 1 − w. For two origins with prevalence p, the share of
   majority–majority among same-origin pairs is w(p) = p²/(p² + (1−p)²); for p ≥ 9/10, w ≥ 81/82.
   So at 90:10 the balanced AUC is within 1/82 of the majority-pair AUC: minority behaviour is invisible.

C3 (K=2 Euclidean SSE can prefer splitting a spread majority). Majority: m points at −1 and m at +1;
   minority: k points at d. True partition SSE = 2m. Partition {−1 group} | {+1 group ∪ minority} has SSE
   m·k·(d−1)²/(m+k), which is < 2m whenever k·(d−1)² < 2(m+k). (1-D squared Euclidean, not spherical.)
-/

open Finset

namespace WordEnergy.PseudowordV3Critic

/-- Mann–Whitney kernel: 1 if same > diff, ½ on ties, 0 otherwise. -/
noncomputable def mw (x y : ℝ) : ℝ := if y < x then 1 else if x = y then 1/2 else 0

/-- Mann–Whitney numerator. -/
noncomputable def mwSum {α β : Type*} (S : Finset α) (D : Finset β) (f : α → ℝ) (g : β → ℝ) : ℝ :=
  ∑ s ∈ S, ∑ d ∈ D, mw (f s) (g d)

theorem oracle_auc_one {α β : Type*} (S : Finset α) (D : Finset β) (f : α → ℝ) (g : β → ℝ)
    (h : ∀ s ∈ S, ∀ d ∈ D, g d < f s) :
    mwSum S D f g = (S.card : ℝ) * D.card := by
  unfold mwSum
  have : ∀ s ∈ S, ∑ d ∈ D, mw (f s) (g d) = (D.card : ℝ) := by
    intro s hs
    have hk : ∀ d ∈ D, mw (f s) (g d) = 1 := fun d hd => by simp [mw, h s hs d hd]
    rw [Finset.sum_congr rfl hk]; simp
  rw [Finset.sum_congr rfl this, Finset.sum_const, nsmul_eq_mul]

theorem mw_union {α β : Type*} [DecidableEq α] (S₁ S₂ : Finset α) (D : Finset β) (f : α → ℝ) (g : β → ℝ)
    (h : Disjoint S₁ S₂) :
    mwSum (S₁ ∪ S₂) D f g = mwSum S₁ D f g + mwSum S₂ D f g := by
  unfold mwSum; exact Finset.sum_union h

theorem mixture_close (w A₁ A₂ : ℝ) (hw1 : w ≤ 1)
    (h1 : 0 ≤ A₁) (h1' : A₁ ≤ 1) (h2 : 0 ≤ A₂) (h2' : A₂ ≤ 1) :
    |w * A₁ + (1 - w) * A₂ - A₁| ≤ 1 - w := by
  have e : w * A₁ + (1 - w) * A₂ - A₁ = (1 - w) * (A₂ - A₁) := by ring
  rw [e, abs_mul, abs_of_nonneg (by linarith : (0:ℝ) ≤ 1 - w)]
  have : |A₂ - A₁| ≤ 1 := abs_le.mpr ⟨by linarith, by linarith⟩
  nlinarith [abs_nonneg (A₂ - A₁)]

/-- share of majority–majority among same-origin pairs. -/
noncomputable def wMaj (p : ℝ) : ℝ := p ^ 2 / (p ^ 2 + (1 - p) ^ 2)

theorem wMaj_ge (p : ℝ) (hp : 9/10 ≤ p) (hp1 : p ≤ 1) : 81/82 ≤ wMaj p := by
  unfold wMaj
  have hden : 0 < p ^ 2 + (1 - p) ^ 2 := by nlinarith
  rw [le_div_iff₀ hden]
  nlinarith

theorem wMaj_mono (p q : ℝ) (hp : 1/2 ≤ p) (hpq : p ≤ q) (hq : q ≤ 1) : wMaj p ≤ wMaj q := by
  unfold wMaj
  have hp' : 0 < p ^ 2 + (1 - p) ^ 2 := by nlinarith
  have hq' : 0 < q ^ 2 + (1 - q) ^ 2 := by nlinarith
  rw [div_le_div_iff₀ hp' hq']
  -- p²((1−q)²) ≤ q²((1−p)²)  ⇔  p(1−q) ≤ q(1−p)  ⇔ p ≤ q  (all factors ≥ 0)
  have h1 : p * (1 - q) ≤ q * (1 - p) := by nlinarith
  have h0 : 0 ≤ p * (1 - q) := by nlinarith
  have : (p * (1 - q)) ^ 2 ≤ (q * (1 - p)) ^ 2 := by nlinarith
  nlinarith

/-- C3: SSE of the merged cluster {m at 1, k at d} about its mean. -/
theorem merged_sse (m k d : ℝ) (hm : 0 < m) (hk : 0 < k) :
    let c := (m + k * d) / (m + k)
    m * (1 - c) ^ 2 + k * (d - c) ^ 2 = m * k * (d - 1) ^ 2 / (m + k) := by
  intro c
  have h : m + k ≠ 0 := by linarith
  simp only [c]; field_simp; ring

theorem true_sse (m : ℝ) : m * (-1 - 0) ^ 2 + m * (1 - 0) ^ 2 = 2 * m := by ring

theorem split_majority_better (m k d : ℝ) (hm : 0 < m) (hk : 0 < k) (h : k * (d - 1) ^ 2 < 2 * (m + k)) :
    m * k * (d - 1) ^ 2 / (m + k) < 2 * m := by
  rw [div_lt_iff₀ (by linarith)]; nlinarith

/-- Instance: 10% minority (m = 45 per lobe, k = 10), offset d = 3: 40/55 < 2. -/
example : (45:ℝ) * 10 * (3 - 1) ^ 2 / (45 + 10) < 2 * 45 := by norm_num

end WordEnergy.PseudowordV3Critic

#print axioms WordEnergy.PseudowordV3Critic.oracle_auc_one
#print axioms WordEnergy.PseudowordV3Critic.mw_union
#print axioms WordEnergy.PseudowordV3Critic.mixture_close
#print axioms WordEnergy.PseudowordV3Critic.wMaj_ge
#print axioms WordEnergy.PseudowordV3Critic.wMaj_mono
#print axioms WordEnergy.PseudowordV3Critic.merged_sse
#print axioms WordEnergy.PseudowordV3Critic.split_majority_better
