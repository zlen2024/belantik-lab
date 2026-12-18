import Std

/-!
Two induced subgraphs of the ideal integer lattice in *Thermalizing Stochastic
Programs*, arXiv:2608.01615v2, §II.2.1. Only interactions among occupied sites
are considered. Finite boundaries, isolation of unused sites, programmable
symmetric weights, numerics, sampler dynamics and retrieval are outside scope.

The first graph is the support of a single pair score in
word_energy/w2e/scale_independent.py (128 signed diagonal couplings, J=0).
The second is a proposed correlated block inspired by the six leaves of IB2.
It adds two selectors, omits within-leaf edges and retains six matching links.
It is a different model. Neither result assumes a particular coupling sign.
-/
namespace WordEnergy.W2EZ1Layout

abbrev Site := Int × Int

def rule (x y : Int) : Bool :=
  (x == 1 && y == 0) || (x == 2 && y == 1) ||
  (x == 2 && y == 3) || (x == 4 && y == 1)

def linked (p q : Site) : Bool :=
  let x := q.1 - p.1
  let y := q.2 - p.2
  rule x y || rule y (-x) || rule (-x) (-y) || rule (-y) x

private theorem short {p q : Site} (h : linked p q = true) :
    -4 ≤ q.1 - p.1 ∧ q.1 - p.1 ≤ 4 ∧ -4 ≤ q.2 - p.2 ∧ q.2 - p.2 ≤ 4 ∧
    (p.1 ≠ q.1 ∨ p.2 ≠ q.2) := by
  simp [linked, rule] at h
  omega

abbrev Dimension := Fin 16 × Fin 8

def place (i : Dimension) (s : Bool) : Site :=
  (6 * (i.1.val : Int), 6 * (i.2.val : Int) + if s then 1 else 0)

theorem matching_injective (i j : Dimension) (s t : Bool)
    (h : place i s = place j t) : i = j ∧ s = t := by
  simp [place] at h
  constructor
  · apply Prod.ext <;> apply Fin.ext <;> omega
  · cases s <;> cases t <;> simp_all <;> omega

/-- The 16 × 8 pairs are isolated from one another even before zeroing
    couplings between occupied sites. Each vertex has exactly its mate. -/
theorem matching_induced (i j : Dimension) (s t : Bool) :
    linked (place i s) (place j t) = true ↔ i = j ∧ s ≠ t := by
  constructor
  · intro h
    have h' := short h
    simp only [place] at h'
    have ij : i = j := by apply Prod.ext <;> apply Fin.ext <;> omega
    subst j
    exact ⟨rfl, by intro e; subst t; omega⟩
  · rintro ⟨rfl, ne⟩
    cases s <;> cases t <;> simp_all [linked, rule, place] <;> omega

theorem matching_bounds (i : Dimension) (s : Bool) :
    0 ≤ (place i s).1 ∧ (place i s).1 < 91 ∧
    0 ≤ (place i s).2 ∧ (place i s).2 < 44 := by
  simp only [place]
  omega

/-- Index zero is the selector. The other six indices label visible spins.
    Translating all sites by (3,1) puts the block inside an 8 × 7 rectangle. -/
def star (s : Bool) (i : Fin 7) : Site :=
  match s, i.val with
  | false, 0 => (0,0)
  | false, 1 => (2,1)
  | false, 2 => (-2,-1)
  | false, 3 => (4,1)
  | false, 4 => (-1,0)
  | false, 5 => (2,3)
  | false, _ => (1,0)
  | true, 0 => (1,4)
  | true, 1 => (-1,3)
  | true, 2 => (-3,3)
  | true, 3 => (3,5)
  | true, 4 => (-1,1)
  | true, 5 => (2,4)
  | true, _ => (0,4)

set_option maxHeartbeats 1500000 in
theorem star_injective : ∀ (s t : Bool) (i j : Fin 7),
    star s i = star t j → s = t ∧ i = j := by decide +kernel

set_option maxHeartbeats 3000000 in
/-- Two six-spoke stars, matched leaves, no selector-selector link or chords.
    The finite check covers all 196 ordered pairs, including self-pairs. -/
theorem star_induced : ∀ (s t : Bool) (i j : Fin 7),
    linked (star s i) (star t j) = true ↔
      (s = t ∧ ((i = 0 ∧ j ≠ 0) ∨ (j = 0 ∧ i ≠ 0))) ∨
      (s ≠ t ∧ i = j ∧ i ≠ 0) := by decide +kernel

end WordEnergy.W2EZ1Layout

#print axioms WordEnergy.W2EZ1Layout.matching_injective
#print axioms WordEnergy.W2EZ1Layout.matching_induced
#print axioms WordEnergy.W2EZ1Layout.matching_bounds
#print axioms WordEnergy.W2EZ1Layout.star_injective
#print axioms WordEnergy.W2EZ1Layout.star_induced
