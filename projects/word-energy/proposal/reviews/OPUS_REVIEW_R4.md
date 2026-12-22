# Examiner's review, round 4: Word2Energy master's proposal

Re-examined from scratch: the `.tex`, all 15 rendered pages, the three figures and their script. Same rubric, weights and strictness. Date: 23 December 2026.

## 1. Score: 9.6 / 10 (weighted value 9.56)

| Criterion | Weight | R1 | R2 | R3 | R4 | What still costs marks |
|---|---:|---:|---:|---:|---:|---|
| 1. Alignment with the guide | 25% | 5.5 | 8.5 | 9.3 | 9.6 | Search record lacks exact queries; compute total awaits a pilot |
| 2. Technical correctness and argument | 25% | 5.0 | 7.5 | 9.1 | 9.6 | Two closely related hardware papers not yet covered |
| 3. Clarity for a lecturer | 15% | 6.0 | 8.5 | 9.2 | 9.6 | Very little |
| 4. Figures | 15% | 5.0 | 8.3 | 9.2 | 9.4 | Scale in Figure 1(c); shading in Figure 2 |
| 5. Writing, citations, layout | 10% | 5.0 | 8.4 | 9.2 | 9.4 | Table caption spacing; oversized alignment table |
| 6. No results, no unsupported claims | 10% | 9.0 | 8.0 | 9.5 | 9.7 | Very little |

**The proposal passes 9.5, narrowly.** I found no new technical error. The remaining fixes are cosmetic or a single clause each. The score rates the proposal as a plan; it says nothing about whether the experiments will succeed.

## 2. Figure 1 after the author's change

**The author's request improves the figure.** Panels (a) and (b) describe a constraint, while the old panel (c) described a solution, so the three were not on the same level. They now form one argument:

- (a) **demand:** a dense output needs 300 couplings;
- (b) **supply:** a p-bit has at most 16;
- (c) **shortfall:** 284 inputs have no direct link.

Panel (c) is strictly the consequence of (a) and (b), not a third independent constraint. That is acceptable, and "The mismatch" is an honest title.

**Accuracy:** the arithmetic is right (300 − 16 = 284). "Direct link" is the correct wording, because other routes such as decomposition or extra spins exist.

**Consistency with the text:** §1.2 refers to all three panels correctly. No text still claims that Figure 1 shows Word2Energy. Word2Energy is first drawn in Figure 2, in the methodology, which is the right place.

**One weakness:** the panel shows **one** solid line labelled "16 can be coupled". A reader may ask where the other 15 are. The drawing is roughly to scale (15 lines for 300 inputs, so about 20 inputs each), but nothing says so. I tested a version with 16 solid lines; it made 16 look like the majority. **Keep the current drawing and explain the scale** (H1).

## 3. Checks on the other changes

| Item | Result |
|---|---|
| Two-part decision rule | Clear and correct. |
| Nested graphs | Feasible: a two-colourable graph with 6 couplings per spin always splits into perfect matchings, so levels 2 and 4 can be nested inside 6. The *k* = 16 graph contains them all. |
| Compute example | Correct: 10^7 × 2 × 10^5 = 2 × 10^12. |
| Final benchmark criteria | Suitable. The missing name is properly marked. |
| SimLex-999 status | Consistent in §3.3, §3.6 and §3.10. |
| "M4" label | Fully visible. |
| Table and equation numbers | Present and in order. |

## 4. Remaining fixes

None is required to stay above 9.5. All are quick.

**H1. Figure 1 caption, panel (c).** Replace:

> (c) For *d* = 300, one p-bit can couple directly to at most 16 of the inputs, even if each input occupies only one p-bit; the other 284 have no direct link. Each drawn line stands for about 20 inputs. Schematic, not the Z1 layout.

**H2. Figure 2 caption.** The shading was explained in the old Figure 1 and is now unexplained. Add before "Schematic.":

> In the graphs, shading indicates field values; in the samples, filled and open circles are the two spin states.

**H3. §1.2, third paragraph.** Point the reader to the design, since Figure 1 no longer shows it:

> All words share one sparse spin graph, and each word has its own fields and couplings on it (Figure 2, Section 3.2).

**H4. Table captions.** In Tables 1, 2, 4, 5 and 6 the caption sits on the top rule. Add to the preamble:

    \usepackage{caption}
    \captionsetup[table]{skip=6pt}

**H5. Table 5 (alignment matrix).** `\footnotesize` is placed outside the `table` float, which resets the size, so the table prints at full size. Move it inside, directly after `\centering`.

**H6. Figure 3 label.** WP2 still says "coupling budget", but its output is now the placement and host-cost table. Use:

> WP2  Formulation and placement (RQ1)

**H7. §3.4, compute.** The repeated graph in §3.5 adds one more exact run. After "shared couplings)" add:

> , plus the repeat with a second graph

**H8. §2.3, when the papers have been read.** Add one sentence on copy-node sparsification (Sajeeb et al., 2025) and time-multiplexed connectivity (Nikhar et al., 2024). The supervisor probably knows this work and may ask.

## 5. Needed from the author or institution before submission

- Institution, programme, student number, supervisor, date, template and citation style.
- **Confirmation of a final benchmark that has never been scored in this project.** SimVerb-3500 and Stanford Rare Words appear in the project's newer v4 protocols, so check them before choosing either.
- Agreement on *n*, seeds, corpus, programme length and compute budget.

## 6. Defence questions to prepare

1. *Why not simply use Z1T's sparse projections?* They keep a conventional embedding. This study tests the representation itself.
2. *What does the chip do if the host does the comparison?* It draws the samples. RQ1 measures how much work remains on the host.
3. *What if couplings do not help?* That answers RQ2 at this scale. The two contrasts show whether p-bits or parameters are saved.
4. *Why 32 spins?* It allows exact reference values, and 6 couplings per spin can be placed within the published Z1 pattern.

## 7. Limits of this review

- Placement was checked on an ideal grid without core boundaries, word spacing or per-edge programming limits.
- Amico et al. was read only in part, through a summarising tool. The author should check the sentence saying that field-only updates are undocumented against the full paper.
- Most general NLP references were not opened in any round, and my novelty search was brief.
- No Lean proof was attempted. The formulas were derived and checked numerically on small models.
- The same examiner wrote all four reviews and suggested much of the replacement wording. The supervisor's reading is the independent test.
