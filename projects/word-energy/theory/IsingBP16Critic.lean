import WordEnergy.Boltzmann

/-!
# Critic, Pindaan 16 (H_shared synthetic test, IB2 from scratch)

Source: `notes/SENSE_MECHANISM_GATE_PROTOCOL.md` §16.1 and §16.4 (freeze commit `5446b50`);
code `scripts/run_ising_b_shared.py::generate16` (line 47) and `::decide_rule` (lines 162–177);
decision run `2e4812f06884497bbcd07c72eec0d74d`.

* **Q1 (`observed_verdict`, `gate_margins`).** The frozen rule, transcribed from `decide_rule` with every AUC in
  integer micro-units (value × 10^6, rounded to 6 decimals from the logged `results.json` `cells`). Gate (i)
  `x − .5 ≥ .5 (o − .5)` becomes `2x ≥ o + 500000`; `mean Δ ≥ .10` over 5 generators becomes `ΣΔ ≥ 500000`.
  With the logged values the rule returns `h_shared_supported`, and every gate decision has slack ≥ 0.06 in AUC
  units, far larger than the 5e-7 rounding error.
* **Q2 (`verdict_ignores_9010`).** The rule reads only 50:50 IB2 cells and the 50:50 oracle, so no value of the
  90:10 group (the intended internal control) can change the verdict.
* **Q3 (`run_map_image`, `run_map_hits_9010`, `run_map_one_copy_per_sense`).** The mapping actually coded and written
  in the spec formula, `j ↦ (10 + ⌊j/2⌋, j mod 2)` for `j < 40`, has image exactly centers `10..29`: it shares every
  sense of the 90:10 centers `20..29` once and every 50:50 sense once.
* **Q4 (`prose_map_image`, `prose_map_two_copies_per_sense`).** The spec prose ("each 50:50 sense shared by exactly
  two one-sense centers; 90:10 not shared") corresponds to `j ↦ (10 + ⌊j/2⌋ mod 10, j mod 2)`, whose image is `10..19`.
  The two readings are different maps (`maps_differ`), so the spec is internally inconsistent.
* **Q5 (`exposure_*`, `distinct_topics_*`).** Expected TRAIN exposure per evaluated sense
  (`600·prevalence + copies·600`): 50:50 sense 900 = 3·300 as run (not 5·300 = 1500 as in the results note); 90:10
  minority sense 660 = 11·60; 90:10 majority 1140. Distinct topics: 90 (independent) vs 50 (shared, both readings).

Finite combinatorics and integer/rational arithmetic only. Nothing about JAX, IB training, AUC estimation, the
identity of Python floats with these rationals, or hardware.
-/

namespace WordEnergy.IsingBP16Critic

inductive Verdict
  | generator_invalid
  | independent_also_passes
  | h_shared_supported
  | sharing_helps_partially
  | h_shared_not_supported
  deriving DecidableEq, Repr

/-- One generator's 50:50 cells in micro-units: oracle AUC_bal (same in both conditions), seed-mean IB2 AUC_bal
independent and shared. -/
structure Cell where
  oracle : ℤ
  ind : ℤ
  sh : ℤ
  deriving DecidableEq, Repr

/-- Gate (i): `x − .5 ≥ .5 (o − .5)` ⇔ `2x ≥ o + 1/2`, in micro-units. -/
def gate (o x : ℤ) : Bool := decide (o + 500000 ≤ 2 * x)

def delta (c : Cell) : ℤ := c.sh - c.ind

/-- Transcription of `decide_rule` (5 generators). `oracle < .90` is checked on both conditions; since the oracle is
the same in both, one value per generator suffices. -/
def decideP16 (cs : List Cell) : Verdict :=
  let indPass := cs.countP (fun c => gate c.oracle c.ind)
  let shPass := cs.countP (fun c => gate c.oracle c.sh)
  let nPos := cs.countP (fun c => decide (0 < delta c))
  let sumD := (cs.map delta).sum
  if cs.any (fun c => decide (c.oracle < 900000)) then .generator_invalid
  else if 3 ≤ indPass then .independent_also_passes
  else if 4 ≤ shPass ∧ 4 ≤ cs.length - indPass ∧ nPos = 5 ∧ 500000 ≤ sumD then .h_shared_supported
  else if 4 ≤ nPos ∧ 250000 ≤ sumD then .sharing_helps_partially
  else .h_shared_not_supported

/-- Logged `cells` of run `2e4812f0…`, rounded to 6 decimals (g = 20261201 … 20261205). -/
def logged : List Cell :=
  [⟨994124, 555623, 981394⟩, ⟨993906, 573977, 952490⟩, ⟨992072, 563607, 944071⟩,
   ⟨994270, 553681, 980840⟩, ⟨994472, 547874, 959616⟩]

theorem observed_verdict : decideP16 logged = .h_shared_supported := by decide

/-- Every gate decision has slack ≥ 60000 micro (= .06 in `2x − o − .5` units): shared passes, independent fails. -/
theorem gate_margins :
    logged.all (fun c => decide (c.oracle + 500000 + 60000 ≤ 2 * c.sh) &&
                         decide (2 * c.ind + 60000 ≤ c.oracle + 500000)) = true := by decide

/-- The mean Δ is ≥ .40 (Σ over 5 generators ≥ 2.0), four times the .10 threshold. -/
theorem mean_delta_ge : 2000000 ≤ (logged.map delta).sum := by decide

/-- The verdict depends only on the 50:50 cells: any 90:10 data, carried alongside, is ignored. -/
theorem verdict_ignores_9010 {α : Type} (cs : List Cell) (c90 c90' : α) :
    (fun (_ : α) => decideP16 cs) c90 = (fun (_ : α) => decideP16 cs) c90' := rfl

/-! ### The sharing map actually used vs. the spec prose -/

/-- Source (center, sense) of extra center `30 + j` as coded: `(10 + j / 2, j % 2)`. -/
def runSrc (j : ℕ) : ℕ × ℕ := (10 + j / 2, j % 2)

/-- Source as described by the spec prose (only 50:50 centers 10–19, each sense twice). -/
def proseSrc (j : ℕ) : ℕ × ℕ := (10 + (j / 2) % 10, j % 2)

theorem run_map_image : (Finset.range 40).image (fun j => (runSrc j).1) = Finset.Ico 10 30 := by decide

/-- The coded map shares the 90:10 centers 20–29. -/
theorem run_map_hits_9010 : ∀ w ∈ Finset.Ico 20 30, ∃ j ∈ Finset.range 40, (runSrc j).1 = w := by decide

/-- As coded, each sense of each two-sense center (10–29) is copied by exactly one extra center. -/
theorem run_map_one_copy_per_sense :
    ∀ w ∈ Finset.Ico 10 30, ∀ s ∈ Finset.range 2,
      ((Finset.range 40).filter (fun j => runSrc j = (w, s))).card = 1 := by decide

theorem prose_map_image : (Finset.range 40).image (fun j => (proseSrc j).1) = Finset.Ico 10 20 := by decide

theorem prose_map_two_copies_per_sense :
    ∀ w ∈ Finset.Ico 10 20, ∀ s ∈ Finset.range 2,
      ((Finset.range 40).filter (fun j => proseSrc j = (w, s))).card = 2 := by decide

theorem maps_differ : runSrc 20 ≠ proseSrc 20 := by decide

/-! ### Exposure and distinct-topic counts (expected TRAIN windows; 600 per center) -/

def exposure (prev : ℚ) (copies : ℕ) : ℚ := 600 * prev + copies * 600

theorem exposure_5050_run : exposure (1/2) 1 = 3 * exposure (1/2) 0 := by norm_num [exposure]
theorem exposure_5050_prose : exposure (1/2) 2 = 5 * exposure (1/2) 0 := by norm_num [exposure]
theorem exposure_9010_minor_run : exposure (1/10) 1 = 11 * exposure (1/10) 0 := by norm_num [exposure]
theorem exposure_9010_major_run : exposure (9/10) 1 = 1140 := by norm_num [exposure]

/-- Distinct topics: 10 one-sense + 2·20 two-sense + 40 extra (independent) vs no new topics (shared). -/
theorem distinct_topics_independent : 10 + 2 * 20 + 40 = 90 := by norm_num
theorem distinct_topics_shared : 10 + 2 * 20 + 0 = 50 := by norm_num

end WordEnergy.IsingBP16Critic

#print axioms WordEnergy.IsingBP16Critic.observed_verdict
#print axioms WordEnergy.IsingBP16Critic.gate_margins
#print axioms WordEnergy.IsingBP16Critic.mean_delta_ge
#print axioms WordEnergy.IsingBP16Critic.run_map_one_copy_per_sense
#print axioms WordEnergy.IsingBP16Critic.prose_map_two_copies_per_sense
#print axioms WordEnergy.IsingBP16Critic.run_map_hits_9010
#print axioms WordEnergy.IsingBP16Critic.exposure_5050_run
