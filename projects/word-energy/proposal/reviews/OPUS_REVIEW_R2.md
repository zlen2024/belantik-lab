# Examiner's review, round 2: Word2Energy master's proposal

Re-examined from scratch: the rewritten `.tex`, the 13-page PDF (all pages viewed), the three figures and their script. Same rubric and weights as round 1. Date: 23 December 2026.

## 1. Score: 8.2 / 10 (round 1: 5.7)

| Criterion | Weight | R1 | R2 | Main reason |
|---|---:|---:|---:|---|
| 1. Alignment with the guide | 25% | 5.5 | 8.5 | Complete chain from problem to method. Missing: compute estimate, decision rule, stated expectations. |
| 2. Technical correctness and argument | 25% | 5.0 | 7.5 | The argument now holds and the overlap formulas are correct. The *k* = 16 arm cannot be placed on Z1, and one hardware rationale is unsupported. |
| 3. Clarity for a lecturer | 15% | 6.0 | 8.5 | Direct and readable. |
| 4. Figures | 15% | 5.0 | 8.3 | Correct and professional. Small gaps in Figure 1(c) and layout. |
| 5. Writing, citations, layout | 10% | 5.0 | 8.4 | Good. Split tables and some incomplete references. |
| 6. No results, no unsupported claims | 10% | 9.0 | 8.0 | No scores reported, but the evaluation-separation statement is not accurate for SimLex-999. |

The core argument is now sound: the difficulty is dense interactions, not vector length. This is a defensible master's proposal. What remains is mostly about experimental design.

## 2. Checks on the new technical content

**Overlap identity and estimator: correct.** E_pA[exp(−β(E_B−E_A)/2)] = Z_avg/Z_A and the matching term for B is Z_avg/Z_B. Their product is BC², so the square root is right and the normalisers cancel. Enumeration of an 8-spin bipartite model agreed to about 15 digits at three parameter scales.

**Exact Z for n = 32: correct.** Summing one group of 16 gives 2^16 terms.

**Figure graphs: correct.** The word graph is an 8-cycle: two-colourable, no triangles.

**Z1T embedding on the host: now confirmed.** The Figure 6 caption on the Z1T page lists embedding among the XPU/FPGA tasks. This closes an item left open in round 1.

## 3. Remaining findings, ranked

### Must fix

**F1. The coupling levels do not fit n = 32 (§3.4, §3.5).**
With 32 spins in two groups of 16, *k* = 16 means every spin joins every spin of the other group. That is the complete bipartite graph K(16,16), with 256 couplings. Two problems follow:
- It is the *densest* two-colourable graph of that size, so it is not a sparse arm.
- It **cannot be placed directly on Z1**. In K(16,16), spins in one group share all 16 neighbours. On the published offsets, two different p-bits share at most 7.

*k* = 8 is also doubtful: it needs 128 couplings. My heuristic search over 16+16 patches found at most 125. This is not a proof that 128 is impossible. Regular graphs with *k* = 2, 4 and 5 do fit inside a compact 32-site patch, and a patch with minimum degree 6 exists.

As written, the proposal would discover this only in WP2, after promising the arms. Replace the first row of the table and the note below it:

> **Word2Energy, *k* ∈ {0, 2, 4, 6}, *n* = 32** — Effect of the coupling limit on graphs chosen to fit the published Z1 connection pattern.
>
> **Word2Energy, complete two-group graph (*k* = 16), *n* = 32** — Dense reference for the same spins. It cannot be placed directly on Z1 and shows what the sparse graphs give up.

> The limit of 16 applies to each p-bit, but a graph of only 32 spins cannot use it fully within the Z1 pattern. Couplings not used inside a word remain available for couplings between words in the later context extension.

Change "maximum degree *k* ≤ 16" in §3.2 accordingly, and make step 1 of §3.5 read: "Select each graph as a subgraph of the published Z1 connection pattern…". This turns a weakness into a strong point for a chip-design supervisor.

**F2. SimLex-999 is not unseen (§3.3, §3.6, §3.10).**
Project notes show that earlier models were already scored on 996 of the 999 SimLex pairs, and on several other similarity sets. The v1 notes also describe a WordNet development panel. Fixing a split now does not make those items unseen. The current sentence therefore gives the supervisor a false assurance. Replace it:

> Exploratory development preceded this proposal and informed its design. Its scores are not reported here. Some public benchmarks, including SimLex-999, were used in that work. They will therefore serve as development or secondary measures. The primary final test will use a benchmark that has not been scored in this project, fixed in the protocol before training.

SimVerb-3500's test part is a natural similarity candidate, but project protocols for a newer version already plan to use it. The author must check whether it has been opened. The WordNet retrieval words must also exclude the earlier panel.

There is a second reason. Splitting 999 pairs leaves about 500, and a rank correlation on 500 pairs has a 95% interval of roughly ±0.08. Small effects of *k* could not be seen. Use a separate development set and keep the final set whole.

**F3. The reason given for shared couplings is not supported (§3.2).**
The text says design (ii) matters because reprogramming couplings is expensive. In Amico et al., the host sends "a new set of couplings and biases" together, and clamping is described as about as expensive as flashing. Fields are not shown to be cheaper to change. **My round 1 note suggested this rationale; it went beyond the source.** Replace:

> The second design stores and writes fewer parameters per word. The coupling terms also cancel in *E_B* − *E_A*, so the host needs only the field differences to score a sample. Whether fields can be updated without rewriting couplings on hardware is not documented in the sources reviewed.

**F4. The cost of programming words is missing (RQ1, §3.2).**
Each word is a separate program. Amico et al. advise re-flashing no more than about once per second. A supervisor will ask how a vocabulary is loaded. The answer is favourable and should be given:

> Many words can be placed side by side and sampled together. At 32 spins per word, a chip with 269,568 p-bits could hold at most about 8,400 words, before allowing for spacing and boundaries. Samples can be drawn once per word and stored, so a query needs no reprogramming. The host then evaluates stored samples under pairs of words. This host work, and the data it requires, will be counted in RO1.

Cite Verdon et al. for the p-bit count. Say openly that the chip samples and **the host does the comparison**; this is the honest boundary of the design.

### Should fix

**F5. RQ3 has a known theoretical answer to test (§3.2, §3.6).** The relative variance of one sample in either expectation is exactly 1/BC² − 1. With *N* independent samples from each word, to first order:

    relative error of the BC estimate ≈ sqrt[(1/BC² − 1) / (2N)]

Similar words are therefore cheap to compare and dissimilar words costly. In my 8-spin test with 256 samples, the error was small at BC = 0.57, but at BC = 0.012 the average estimate was about 30% too low. Replace "is expected to need more samples as two distributions move apart":

> For independent samples, the relative variance of each expectation is 1/BC² − 1, so the sample cost rises steeply as the overlap falls. This favours ranking close neighbours, which have high overlap. RQ3 tests how far this holds for correlated Gibbs samples.

Label the formula as the author's derivation and check it independently.

**F6. No decision rule or expectation (§3.6).** "Differences are interpreted with their intervals" is vague. Add:

> The main contrast is the largest placeable *k* against *k* = 0 with matched parameter count. A benefit of couplings will be claimed only if the paired bootstrap interval for the difference excludes zero and the direction agrees across seeds. Otherwise the result will be reported as no demonstrated benefit.

**F7. Matched control exists only for *k* = 16 (§3.4).** Independent spins are cheap, so match each level. Parameters are 32 + 16*k*: 64, 96, 128 and 288 for *k* = 2, 4, 6, 16. Use independent-spin models with those numbers of spins.

**F8. The training score needs an offset (§3.5).** log BC is never positive, so a sigmoid of a scaled log BC cannot exceed 0.5 for observed pairs. Write "a skip-gram-style objective on a scaled **and shifted** log BC score". Also state that each word has one parameter set, whereas SGNS uses separate word and context vectors.

**F9. The binary baseline is under-defined (§3.4).** Tissier et al. binarise existing vectors and report 128- and 256-bit codes, so "trained on the same corpus" needs explaining and 32 bits is outside their reported sizes. Replace:

> **Binary embeddings, 128 and 256 bits** — obtained by binarising the SGNS vectors trained on the same corpus.

If 32 bits is kept, call it a size-matched stress test. Report **stored bits per word** for all arms: a 32-spin word with 288 real parameters is not a 32-bit code.

**F10. Hardware limits on values are ignored (§3.2).** Amico et al. use caps on |J| and |h|. Add: "Fields and couplings will be bounded during training, and sensitivity to rounding will be reported."

**F11. No compute estimate.** Guide §14 asks for feasibility. Each exact Z costs 65,536 terms and must be repeated for every training pair, so this is the main cost. Add a sentence giving the planned number of pairs, arms and seeds, with GPU-hours measured in a WP2 pilot `[to confirm with supervisor]`.

### Polish

| # | Location | Fix |
|---|---|---|
| F12 | RQ1 | Partly answered by §3.2 already. Sharpen: "Which spin graphs for a word can be placed within the Z1 connection pattern, and how much programming, readout and host computation does a comparison require?" |
| F13 | Figure 1(c) | Shading is unexplained and no spin is highlighted. Add to the caption: "Shading indicates field values." Highlight one spin as in (a) and (b). |
| F14 | Figure 3 | The WP2 label touches the first grid line. Widen the left margin. Add a thesis-submission milestone, M4. |
| F15 | Pages 8–10 | Two tables leave one row on the next page. Keep each table whole. Page 3 has a quarter-page gap because Figure 1 uses `[H]`; use `[tbp]`. |
| F16 | Headings | The title page and appendix say "Chapter"; headings say "1 Introduction". Use "Chapter 1: Introduction". |
| F17 | References | Niazi: add 7, 610–619. Yang: list all authors (Yang, S., Grimaldi, A., Bao, Y., Raimondo, E., Si, J., Finocchio, G. and Yang, H.). Dahl: ICML 2012, pp. 679–686. Move THRML to E, under "Extropic (2025)". Tissier: pp. 7104–7111. |
| F18 | Abstract | "what sparse coupling costs in semantic quality and computation" → "…in semantic quality and sampling effort", because speed is out of scope. |
| F19 | Appendix A | Honest, but still lacks exact queries. Acceptable for now, since WP1 repeats the search. Add the queries actually used if they are available. |
| F20 | §2.3 | The proposal mentions chaining but not copy-node sparsification or time-multiplexing. Read Sajeeb et al. (2025) and Nikhar et al. (2024), then add one sentence. Leaving out unread papers was the right decision. |

**Title:** keeping "Using THRML" is the author's choice. No marks deducted.

## 4. What stands between this and above 9.5

**The writer can fix now:**
1. F1: coupling levels that fit Z1, with *k* = 16 as a dense reference.
2. F2: an accurate disclosure and a new primary test.
3. F3 and F4: corrected rationale, and the programming and host-cost account.
4. F5 to F11: sample-cost formula, decision rule, matched controls, score offset, binary baseline, value bounds, compute estimate.
5. F12 to F19: polish, especially split tables and references.

F1 to F4 should bring the score to about 9.0. Adding F5 to F11 should bring it to about 9.4. The polish items then decide whether it passes 9.5. These are estimates; the next version must be examined again.

**Only the author or institution can supply:**
- Institution, programme, student number, supervisor, date, official template and citation style.
- Confirmation of which benchmarks have already been opened, including SimVerb-3500 and the WordNet panel. **This one affects the score**, because F2 cannot be closed correctly without it.
- Programme length, compute budget, and agreement on *n*, seeds and corpus.

Administrative placeholders cost no marks. A proposal can pass 9.5 with them, but it cannot be submitted with them.

## 5. What was and was not verified

**Verified:** estimator and variance formula by derivation and enumeration on 8-spin models; at most 7 shared neighbours between distinct sites on the four published offsets, on an ideal unbounded grid; *k*-regular fit in one compact 32-site patch by maximum flow; earlier SimLex use in local notes; Z1T embedding location; Amico statements on flashing and clamping.

**Limits:**
- Web pages were read through a summarising fetch tool, and only the first part of the Amico paper was covered. A later section could address updating fields alone.
- The *k* = 8 result is a failed search, not a proof.
- The ±0.08 interval is an approximation for one correlation; paired differences can be tighter.
- The Z1T page gives inconsistent coupling-parameter counts. Independent edges look likely but are not stated outright, so the proposal is right to keep this as an assumption.
- Dahl was checked at abstract level; its ICML pages and the Tissier page numbers come from search results. Hinton and Salakhutdinov, Miller, and several NLP references were not opened.
- No Lean proof was attempted; the formulas have derivations and numerical checks only.
