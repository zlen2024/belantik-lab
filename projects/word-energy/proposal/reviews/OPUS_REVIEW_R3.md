# Examiner's review, round 3: Word2Energy master's proposal

Re-examined from scratch: the `.tex`, all 14 rendered pages, and the three figures. Same rubric, weights and strictness. Date: 23 December 2026.

## 1. Score: 9.2 / 10

| Criterion | Weight | R1 | R2 | R3 | What still costs marks |
|---|---:|---:|---:|---:|---|
| 1. Alignment with the guide | 25% | 5.5 | 8.5 | 9.3 | No total for compute; final benchmark has no selection criteria |
| 2. Technical correctness and argument | 25% | 5.0 | 7.5 | 9.1 | Decision rule tests only one kind of fairness; graph choice across *k* not controlled |
| 3. Clarity for a lecturer | 15% | 6.0 | 8.5 | 9.2 | A few loose definitions |
| 4. Figures | 15% | 5.0 | 8.3 | 9.2 | "M4" is cut off in Figure 3 |
| 5. Writing, citations, layout | 10% | 5.0 | 8.4 | 9.2 | Most tables have no number or caption |
| 6. No results, no unsupported claims | 10% | 9.0 | 8.0 | 9.5 | One source wording issue (G3) |

The proposal is coherent, honest and close to ready. No severe fault remains. The findings below are small, but G1 and G2 affect how the main result would be interpreted.

## 2. Checks on the new content

| Item | Result |
|---|---|
| *k* = 6 with *n* = 32 fits the Z1 pattern | **Confirmed.** I found a 16+16 placement with exactly 6 couplings per spin (96 distinct edges, all on the published offsets, ideal unbounded grid). My search for *k* = 7 reached 111 of 112 edges, so 6 is a sensible level. That search is not a proof that 7 is impossible. |
| *k* = 16 as a dense reference | Correct, and correctly described as not directly placeable. |
| Parameter counts 64, 96, 128, 288 | Correct: 32 + 16*k*. |
| Relative-error formula | Correct to first order for independent samples. |
| 2 × 10^5 state terms per pair | Correct: 3 × 65,536 = 196,608. |
| About 8,400 words per chip | Correct as an upper bound: 269,568 / 32 = 8,424. |
| Disclosure of SimLex-999 | Now accurate. |
| Niazi and Yang references | Match the Crossref records. |

## 3. Remaining findings

### Should fix before submission

**G1. The decision rule answers only half of RQ2 (§3.6).**
It compares *k* = 6 on 32 spins with 128 independent spins. That is fair *per parameter*, but the control uses **four times as many p-bits**. A chip designer will also ask what couplings add *per p-bit*. The two comparisons can disagree, and the rule should say how each is read. Replace the bullet:

> **Decision rule:** two contrasts are fixed in advance for the largest placeable *k*. (a) *Per p-bit*: against *k* = 0 with the same 32 spins. (b) *Per parameter*: against independent spins with the same number of parameters, which use more p-bits. For each contrast, a benefit is claimed only if the paired bootstrap interval, adjusted for two comparisons, excludes zero and its direction agrees across seeds. Otherwise it is reported as no demonstrated benefit. A gain in (a) but not (b) would mean that couplings save p-bits but not parameters.

Adjust §1.6 to match: "it would indicate that fields alone are enough at the scale studied" → "it would indicate that, at the scale studied, couplings add little beyond fields".

**G2. Changing *k* also changes the graph (§3.4, §3.5).**
If each level uses an unrelated graph, a difference could come from the layout, not from *k*. Add to step 1 of §3.5:

> The graphs are nested, so that each level keeps the couplings of the level below and adds new ones. One level is repeated with a second graph to show how much results depend on the particular layout.

Also change the opening of §3.2 to "**Within each experimental arm,** all words share a two-colourable graph…".

**G3. Source wording on reprogramming (§3.2, "Loading a vocabulary").**
"Slow relative to sampling" is not quite what the passage I checked says. It compares *energy cost* and advises infrequent re-flashing. Replace the first sentence:

> Reprogramming is reported to be costly relative to sampling, and re-flashing at most about once per second is advised (Amico et al., 2026).

**G4. Compute has a unit cost but no total (§3.4).** Add after the first sentence:

> For example, 10^7 training pairs would need about 2 × 10^12 state terms per arm and seed. Five arms need these sums (*k* = 2, 4, 6, 16 and shared couplings); independent-spin arms have a closed form.

The pair count is an illustration, to be replaced after the pilot.

**G5. The final benchmark needs selection criteria (§3.3).** The name can wait for the author; the criteria need not. Replace the bullet:

> **Final evaluation:** a word-similarity benchmark that has not been scored in this project, with human ratings, a suitable licence, good vocabulary coverage and preferably at least 1,000 pairs, so that intervals are narrow enough to interpret. It will be named in the protocol before training [to confirm with supervisor].

**G6. SimLex-999 is both a tuning set and a secondary measure (§3.6).** Say so where it is listed:

> **Secondary, reported as development results:** SimLex-999 and mean reciprocal rank at 10 for retrieval.

### Small corrections

| # | Location | Fix |
|---|---|---|
| G7 | Figure 3 | The label "M4" is cut off at the right edge, because the last month ends at 6.23 in on a 6.3 in canvas. In `create_proposal_figures.py`, set the month width `mw` to about `.188`. |
| G8 | §3.4 | "Word2Energy, shared couplings" has no *k*. Write "Word2Energy, shared couplings, largest placeable *k*, *n* = 32". |
| G9 | RQ2 | "binary embeddings trained on the same corpus" → "binary embeddings derived from the same corpus". |
| G10 | §3.6 | Define the ranking test: "top-10 rankings over a fixed candidate list". |
| G11 | §3.2 | After "(a first-order result derived for this proposal", add "and valid only when this error is small". |
| G12 | Tables | Only Table 1 is numbered. Number and caption the research-question, definitions, arms, alignment and risk tables. Number the main equations. |
| G13 | §3.7, row RQ1 | Match the new RQ1. Gap: "Placeable graphs and comparison cost unknown". Output: "Placement and host-cost table". |
| G14 | §2.3 | Copy-node sparsification and time-multiplexing are still absent. Leaving out unread papers is correct. Once the author has read them, add one sentence, because the supervisor probably knows this work. |

## 4. Does anything other than author-only information block a score above 9.5?

**Yes, but only small items.** G1 to G13 can all be fixed by the writer now, without new information. G1, G2 and G5 matter most, followed by G4, G7 and G12.

I expect a version with these fixed and no new errors to pass 9.5. That is a judgement, not a guaranteed score.

**Author or institution only:**

| Item | Effect on the score |
|---|---|
| Name of an unopened final benchmark | None, provided the G5 criteria are in place. The author must confirm that it is unopened before the protocol is fixed. |
| Institution, programme, student number, supervisor, date, template, citation style | None, but required before submission. |
| Programme length, compute budget, agreement on *n*, seeds and corpus | None while marked as provisional. |
| Reading Sajeeb et al. and Nikhar et al. (G14) | Very small. |

## 5. Limits of this review

- Placement was tested on the published offsets with an ideal unbounded grid. Core boundaries, isolation from neighbouring words and independent programming of each edge were not tested.
- For Amico et al., I read only the first part of the paper, through a summarising tool. The statement that field-only updates are undocumented should be checked against the full text.
- Most of the general NLP references were not opened in any round.
- My novelty search was brief. The proposal words its gap appropriately.
- No Lean proof was attempted. The formulas were derived and checked numerically on small models.
