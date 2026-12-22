# Examiner's review, round 1: Word2Energy master's proposal

Reviewed: `word2energy_masters_proposal.tex`, its 18-page PDF (all pages rendered and viewed), the three figures and `create_proposal_figures.py`. Compared with the proposal guide, the original design documents, the v1 release files, and selected online sources. Date: 23 December 2026.

## 1. Score: 5.7 / 10

| Criterion | Weight | Score | Main reason |
|---|---:|---:|---|
| 1. Alignment with the guide | 25% | 5.5 | All chapter headings exist, but data, baselines, measures and analysis are deferred. No timeline, no risk table, thin alignment matrix. |
| 2. Technical correctness and argument | 25% | 5.0 | The hardware facts are mostly right. The step from "dense coupling" to "Word2Energy" does not hold as written. The closest prior work is cited but its content is not discussed. |
| 3. Clarity for a lecturer | 15% | 6.0 | Short, plain sentences, but the problem is hidden under caveats. |
| 4. Figures | 15% | 5.0 | Clean drawing. Figure 1 compares unlike things; Figures 1(c) and 2 draw graphs that Z1 cannot host directly. |
| 5. Writing, citations, layout | 10% | 5.0 | Loose citations, project-internal wording, repeated disclaimers, near-empty pages. |
| 6. No results, no unsupported claims | 10% | 9.0 | No experiment result is reported. One disclosure issue (S2-4). |

The proposal is honest and tidy, but it is still a plan to make a plan. An examiner cannot yet see what will be measured or what would count as an answer.

## 2. Panel (c) of Figure 1: is it wrong?

**Yes, the author's suspicion is justified. The statement can be true of a design, but it answers the wrong question and does not support the argument.**

### 2.1 What is acceptable
A word *can* be described by an Ising model whose spins all have degree 16 or less. The v1 design is an example: selector spins each joined to six visible spins.

### 2.2 What is wrong

1. **"One word = one sparse Ising graph" is inaccurate.** The graph (which spins exist and which are joined) is shared by all words. What differs between words is the *values* placed on it. Correct: **one word = one set of fields and couplings (h_w, J_w) on a shared sparse graph.**

2. **Panels (a) and (c) do not compare like with like.** Panel (a) shows a dense *layer*: a d × d matrix between two groups of units. Panel (c) shows the *inside of one word*. The like-for-like partner of (c) is one word vector, and that has **no couplings at all**; it is a list of d numbers. Stored as d fields on d p-bits, it has degree 0 and already satisfies the limit.

3. **So "degree at most 16 inside a word" solves a problem that word vectors do not have.** A chip designer will notice this quickly. The proposal's own simplest case (independent spins, §3.3) also has degree 0.

4. **The drawn lattice cannot be placed directly on Z1.** Z1's graph is two-colourable (Amico et al., 2026, §II.2), so it contains no triangles. The diagonals in panel (c) create 10 triangles. Figure 2's word graph also contains one. Degree ≤ 16 is necessary, not sufficient, as the project's own Z1 plan says.

5. **The original idea is missing.** In the source conversation, words share *one* system and their relation comes from interaction or overlap between landscapes. The Z1-first plan writes this as word terms plus sparse couplings *between* words. Panel (c) shows one isolated word.

### 2.3 Where the 16-coupling limit actually bites

| Place | Couplings needed per unit | Does the limit bite? |
|---|---|---|
| Storing one word vector | 0 | No |
| Inside one Word2Energy word | Chosen by design, k_in | Only if dense internal coupling is wanted |
| Dot product of two vectors | Matching pairs only (component i with component i) | No |
| Overlap of two Word2Energy words | No new edges (see 2.4) | No; the cost is normalisation |
| **Several words interacting in context** | k_in + couplings to other words | **Yes** |
| **Dense layer, d × d** | d per output, more if each value uses several p-bits | **Yes, severely** |
| **Scoring against a whole vocabulary** | Dense readout | **Yes; left to a host** |

The limit is therefore about **matrices and interactions between units, not vector length**. The author's sentence "we can no longer rely on high-dimensional vectors" is too strong. Extropic's Z1T uses model dimension 512 on a degree-16 design by giving each output only **4 input values × 4 p-bits per value = 16 couplings**. The defensible statement is:

> We can no longer rely on *dense matrices* acting on high-dimensional vectors, because each p-bit can combine only a few inputs directly.

### 2.4 A useful fact the proposal should use
For two words on the same graph, with joint state **s** and energy linear in (h, J), the Bhattacharyya overlap is

    BC(A,B) = Σ_s sqrt(p_A p_B) = Z[(E_A + E_B)/2] / sqrt(Z[E_A] · Z[E_B])

The averaged energy has parameters (h_A+h_B)/2 and (J_A+J_B)/2, so it lives on **the same sparse graph**. Comparison adds no couplings. I checked this by enumerating a 6-spin ring: both sides gave 0.19998467. It applies to the full joint state; if hidden spins are summed out first, the identity does not carry over directly.

The remaining difficulty is the partition functions Z. They are not a direct chip readout. They need exact calculation on small or tree-like graphs, or an estimator, probably on the host. This is a real research question for this supervisor and it currently appears nowhere.

### 2.5 Does the overall argument hold?
**Not as written.** It runs: dense vectors need d couplings → Z1 allows 16 → Word2Energy keeps degree ≤ 16. The last step does not replace the dense operation in the first. A coherent version is:

1. Neural networks mix features with dense matrices.
2. A p-bit can combine at most 16 inputs directly.
3. Existing work keeps conventional vectors and makes the *projections* sparse (Z1T).
4. It is less clear whether the *word representation itself* can be defined in spins with local couplings, so that comparison and later word-to-word interaction respect the limit.
5. Word2Energy is a first test of this. It is a starting point, **not yet a replacement for a dense layer**.

Avoid claiming that binary spins give a free advantage. Sixteen couplings can carry 16 one-bit inputs or 4 four-bit inputs, which is the same number of raw bits.

### 2.6 Replacement for Figure 1
Use the same visual grammar in (a) and (c): two groups of units, one highlighted unit, and its coupling count.

- **(a) Dense layer.** Title: "Dense layer (matrix)". Text: "each output reads all *d* inputs" / "*d* = 300 → 300 couplings".
- **(b) Z1 p-bit.** Keep the drawing. Text: "one p-bit: at most 16 couplings".
- **(c) Word2Energy (proposed).** Two small patches, *word A* and *word B*, on the **same** square-lattice template with **no diagonals**. Use different node shading for different fields. Join them with a few cross-links between corresponding spins, flipping the checkerboard colours of B so the graph stays two-colourable. Highlight one spin. Text: "same graph, different **h**, **J** per word" / "*k*_in + *k*_between ≤ 16".

Caption:

> **Figure 1. Where the coupling limit matters.** (a) In a direct mapping of a dense *d* × *d* layer, each output unit needs *d* couplings. (b) A Z1 p-bit has at most 16 (Verdon et al., 2026; Amico et al., 2026). (c) In the proposed Word2Energy design, all words share one sparse graph and differ only in their fields and couplings; couplings inside a word and between words share the same budget of 16. The design is a starting point and does not by itself replace the dense layer in (a). Schematic, not the Z1 layout.

## 3. Findings, ranked by severity

### Severity 1: must fix

**S1-1. Broken problem-to-solution argument** (Abstract, §1.2 Figure 1, §1.3, §2.9). See section 2. Replace §1.3 with:

> Neural language models combine features through dense matrices, in which every output depends on every input. Probabilistic chips offer a different resource. On Extropic's Z1, each p-bit is coupled to at most 16 others (Amico et al., 2026; Verdon et al., 2026). A dense layer with 300 inputs therefore cannot be mapped directly, because each output unit would need at least 300 couplings.
>
> The difficulty lies in dense interactions, not in vector length. High-dimensional vectors can still be used if each output reads only a few inputs. Z1T takes this route: it uses sparse projections with four input values per output (Verdon et al., 2026). Other work adds copy spins or time-multiplexing to emulate dense connectivity, at a cost in spins or time (Sajeeb et al., 2025; Nikhar et al., 2024).
>
> These approaches adapt the network around a conventional embedding. It remains unclear whether the word representation itself can be formulated for sparse coupling, what semantic quality is lost as the number of couplings is reduced, and which operations must stay on a conventional host.
>
> This study addresses that uncertainty with Word2Energy. All words share one sparse spin graph, and each word has its own fields and couplings on it. Word2Energy is a first building block: it tests the representation before any attempt to build a full sparse network.

**S1-2. The closest prior work is reduced to a degree figure** (§1.1, §2.6, §2.9). The Z1T page is a direct answer to the same constraint, yet the proposal cites it only for "16 couplings". A supervisor in this field will ask "why not do what Z1T does?". Add a comparison table to §2.6:

| Approach | What is made sparse | What stays dense or on the host | Open point for this study |
|---|---|---|---|
| Z1T (Verdon et al., 2026) | Projections: 4 values per output | Vocabulary readout, embedding, residuals | Representation is a conventional vector |
| Sparse Boltzmann networks (Niazi et al., 2024) | Network graph | Parameter updates | Images, not word meaning |
| Sparsification with copy nodes (Sajeeb et al., 2025) | Dense graph rewritten | — | Extra spins, slower convergence |
| Fully connected machine (Yang et al., 2026) | Nothing | FPGA interface | Shows sparsity is an architecture choice |
| Word2Energy (proposed) | The word representation | Normalisation, vocabulary search | To be tested |

**S1-3. The gap is asserted, not derived** (§2.9). It asks how Word2Energy's parts "behave together", which presupposes the solution. Closely related strands are also missing:
- Boltzmann machines on words: Dahl, Adams and Larochelle (ICML 2012); Hinton and Salakhutdinov (2009), already in the project bibliography.
- Binary word embeddings: Tissier, Gravier and Habrard (AAAI 2019), 128- and 256-bit codes. **This is an essential comparator**: it is also a binary word representation, without an energy model.
- Sparse Ising machines used for learning: Niazi et al. (Nature Electronics, 2024).

Replacement gap statement:

> Boltzmann machines have been trained on words, embeddings have been compressed to binary codes, and sparse Ising machines have been used to train generative models. Within the search reported here, no study was found that defines each word as an Ising distribution on a degree-limited graph and measures how semantic quality changes with that limit.

**S1-4. RQs are not answerable as written** (§1.5). All four begin "How can…" or "How do…" without a variable or measure. RQ4 joins two unrelated questions. Four broad RQs are heavy for a master's. Replace with three:

> **RQ1 (Formulation).** How can a word and its comparison with another word be formulated on a spin graph in which no p-bit exceeds 16 couplings, and which operations must remain on a host?
>
> **RQ2 (Effect of sparsity).** How does performance on word-similarity tasks change with the number of couplings per spin, and how does it compare with SGNS and binary embeddings trained on the same corpus?
>
> **RQ3 (Sampling).** How closely do THRML samples reproduce exact reference values, and how many samples are needed to preserve word rankings?

> **RO1.** Define the energy function, shared graph and comparison score, and produce a coupling-budget and host/chip partition table.
> **RO2.** Measure word-similarity performance at several coupling limits and compare it with the selected baselines.
> **RO3.** Compare THRML estimates with exact values on small graphs and measure error and ranking agreement against sample count.

Move IB2 to a "Future extension" paragraph in §1.8. Explain why it follows: once words interact in context, k_in + k_between ≤ 16 becomes the binding constraint.

**S1-5. Chapter 3 contains no evaluable method** (§3.3 to §3.8). Phrases of the type "to be developed / specified / confirmed" occur about 13 times. The guide permits `[to confirm with supervisor]`, but beside a concrete provisional choice. Suggested content:

| Element | Provisional choice |
|---|---|
| Model | *n* spins per word, shared bipartite graph, coupling limit *k* ∈ {0, 2, 4, 8, 16}; *n* fixed while *k* varies |
| Reference | Exact calculation on graphs small enough to enumerate or with tractable structure |
| Corpus | WikiText-103 (Merity et al., 2017) |
| Baselines | SGNS on the same corpus and vocabulary; binary embedding; independent spins (*k* = 0); small dense-coupled model where exact calculation is possible |
| Fairness | Same corpus, vocabulary and negative samples; report parameter count and compute separately |
| Primary measure | Spearman correlation with SimLex-999 |
| Secondary measures | A relatedness set such as WordSim-353; retrieval MRR@10 |
| Sampling measures | Error in ⟨s_i⟩ and ⟨s_i s_j⟩, effective sample size, rank agreement |
| Hardware measures | Spins, edges, maximum degree, two-colourability, placement on the published Z1 offsets, host/chip partition |
| Variation | Several prespecified seeds; bootstrap intervals over word pairs, reported separately from seed variation |

All values: `[to confirm with supervisor]`. Note that couplings and parameter count grow together with *k*; include a control matched on parameters.

### Severity 2: important

**S2-1. No timeline.** Guide §11 and §13 expect one. Add a Gantt chart (section 4) and an output for each period.

**S2-2. Risks are one paragraph** (§3.11). Replace with a table:

| Risk | Effect | Response |
|---|---|---|
| Couplings give no semantic gain over *k* = 0 | RQ2 answer is negative | Report it; it shows that sparse fields suffice at this scale |
| Normalisation is intractable for general graphs | No exact reference | Restrict to tree-like or small modules |
| Slow mixing | Unreliable samples | Report ESS; adjust schedule; label result inconclusive |
| Degree is met but placement fails | Hardware relevance limited | Use published offsets as a design rule; report overhead |
| Compute is insufficient | Fewer runs | Reduce vocabulary; state limitation |
| No chip access | No physical claim | Not required for any RQ |

**S2-3. The alignment matrix lacks columns** (§3.12). Guide §9 requires problem, RQ, RO, data, method/comparison, measure/analysis, output. Example row: *Cost of sparsity unknown | RQ2 | RO2 | WikiText-103; SimLex-999 | k = 0–16 vs SGNS, binary | Spearman ρ, bootstrap interval | Quality-versus-coupling curve.* Use a landscape table or small type.

**S2-4. Prior exploration should be disclosed, without results.** The project already has trained releases, and its v1 notes say a WordNet panel was used during development. Presenting an untouched plan, or a hypothesis formed after seeing scores, conflicts with guide §8. Suggested sentence for §3.9:

> Exploratory development preceded this proposal and informed its design. Its scores are not reported here. Final evaluation will use data not used for model selection.

This is the author's decision, but the supervisor should know.

**S2-5. The Ising model section lacks the comparison formula** (§2.5, §3.3). Add the distribution with its normaliser, p_w(s) = exp(−βE_w(s))/Z_w; the identity in 2.4; the independent-spin case, BC = Π_i cosh[β(h_A,i+h_B,i)/2] / sqrt(cosh βh_A,i · cosh βh_B,i); and one sentence saying Z is computed on the host. State that 𝓔 is shared by all words.

**S2-6. Citation errors.**

| Item | Problem | Correction |
|---|---|---|
| Extropic Z1T | Wrong title, no authors or date | Verdon, G., Neagoe, A., Lockwood, O., Morton, S. "Z1T: Sparse Transformer-Like Models for Probabilistic Hardware." Extropic, 4 Sept 2026. Call it a company article |
| Aadit et al. | Called a "preprint" | Nature Electronics 5, 460–468, 2022, doi:10.1038/s41928-022-00774-2 |
| Choi | arXiv only | Quantum Information Processing 7, 193–209, 2008 |
| Amico et al. | Used only for THRML | Also the primary source for Z1 degree, offsets and two-colourability (§II.2) |
| Song and Kingma | Used for the Ising model and p-bits | Keep for EBMs; use Camsari et al. (Phys. Rev. X 7, 031014, 2017) for p-bits |
| Yang et al. | Fully connected design not mentioned | State it; it is a counter-example to "chips must be sparse" |
| "Up to 16" | No boundary note | "16 for most p-bits, fewer at the boundary" |

**S2-7. The search log is not traceable** (page 17). "Web literature and search service" is not a database. "250 MTJ probabilistic Ising" is a search for a paper already known. Give database, exact query, date, hits and reasons kept or dropped, and move the log to an appendix.

### Severity 3: presentation

**S3-1. Citation style.** Linked author names float after the full stop ("…language tasks. Mikolov et al., 2013"). Use `natbib` or `biblatex` with a `.bib` file and write "(Mikolov et al., 2013)" before the full stop. Use IEEE if the faculty requires it. Give full author lists and one consistent reference format.

**S3-2. Repeated caveats.** "Does not" occurs 15 times and "cannot" 6. The points "degree is not a full mapping", "THRML is not hardware" and "no advantage is assumed" recur in most sections. State each once in §1.8 and delete the rest, especially in §1.3, §2.6, §2.10 and §3.8.

**S3-3. Internal wording.** Remove or explain: "working draft", "Status: conceptual proposal", "frozen schedule", "training recipe", "teacher-derived", "release", "MLflow", "Lean". IB2 needs one full sentence of explanation or a neutral name ("an Ising-based sense selector").

**S3-4. Imperatives in §3.9 to §3.11** ("Maintain a clear distinction…", "Report unsuccessful…") read as instructions to the author. Use "The study will…".

**S3-5. Layout.** Page 16 holds two lines; pages 2, 3 and 11 are about half empty. The title block appears twice. Put a title page first, then abstract, contents, chapters. Allow figures to float with text, and use real numbered `\section` commands. Table rows in §3.12 and the search log run together; add row spacing.

**S3-6. Title.** "Using THRML" names a tool. Suggested: **"Word2Energy: Ising-Based Word Representations under the Sparse-Coupling Limit of Probabilistic Hardware"**.

**S3-7. Abstract.** It opens abstractly and ends by saying the experiments will come later. Replacement:

> Neural language models rely on dense matrices, in which every output depends on every input. Probabilistic chips such as Extropic's Z1 couple each p-bit to at most 16 others, so dense layers cannot be mapped to them directly. Existing work makes the network's projections sparse but keeps conventional word vectors. This study asks whether the word representation itself can be designed for sparse coupling. It proposes Word2Energy, in which all words share one sparse spin graph and each word is defined by its own fields and couplings on that graph. The study will formulate the model and its comparison score, measure how word-similarity performance changes with the number of couplings per spin, compare it with skip-gram and binary embeddings, and check THRML sampling against exact values. The expected contribution is a measured account of the semantic cost of sparse coupling and a clear division of work between chip and host. The study uses simulation only. Context-dependent meaning is left as a later extension.

**S3-8. Significance (§1.7)** should speak to the supervisor: what a chip designer learns (useful couplings per p-bit, need for normalisation support, host traffic).

## 4. Figures

| Figure | Verdict | Action |
|---|---|---|
| 1 Problem | Attractive, but the argument is wrong | Redraw as in 2.6 |
| 2 Pipeline | Useful; keep | Remove the triangle; draw **one shared graph** with different shading for A and B; mark chip/THRML steps and host steps; put the overlap formula in the score box; "7 bars" should be labelled "a few of the 2^n states"; replace "huge, large" with "candidate 1, 2, 3" so it cannot be read as output |
| 3 Roadmap | Repeats §3.12; four stages against five in the text; its RQs are worded differently from §1.5 | Rebuild around the three RQs with inputs, method, measure and decision point, or replace with the Gantt chart |
| New: Gantt chart | **Needed** | Work packages against months, with milestones |
| New: coupling budget | Optional, valuable | Small table or bar: k_in, k_between, spare, total 16 |

Do not add more than this. Four figures are enough. The unused image files in `figures/` should stay out.

## 5. Items only the author or institution can supply

- Institution, faculty, programme, student ID, supervisor's name, submission date.
- Official template, citation style, page limits.
- Programme length and start date (needed for a real timeline).
- Compute budget and any chip access.
- Agreement on benchmarks and baselines with the supervisor.
- Whether to disclose earlier exploratory work, and how.

**Treatment in the score:** no marks were deducted for missing administrative facts. Marks were deducted where a provisional value could reasonably have been given (generic timeline, provisional dataset and measures). Use clear placeholders, not invented details.

## 6. What is needed to exceed 9.5

1. Figure 1, §1.3, the abstract and §2.9 all tell the corrected story in section 2 (S1-1, S1-3).
2. Z1T and the other close work are compared critically (S1-2).
3. Three measurable RQs and ROs, consistent in text, figures and matrix (S1-4).
4. Chapter 3 names provisional data, baselines, coupling levels, measures and analysis (S1-5), with full alignment matrix, risk table and timeline.
5. The comparison formula and the host/chip split are explicit (S2-5).
6. Every citation is corrected and formatted by a bibliography tool; the search log is traceable.
7. Each caveat is stated once; no near-empty pages.
8. Figures contain no graph that violates the hardware rule they illustrate.

Items 1 to 4 should bring the proposal to roughly 8.5. The rest decides whether it passes 9.5. A new examination is needed; this is not a promised score.

## 7. What was and was not verified

**Checked:** local design documents, v1 code and configuration; the v1 pair graph (298 spins, 380 edges, maximum degree 6); triangle count in Figure 1(c); the overlap identity on one 6-spin example; Crossref records for Aadit, Niazi, Choi and Yang; arXiv or ACL pages for Amico, Sajeeb and Wada; web pages for Z1T and part of the Amico full text, read through a summarising fetch tool.

**Not verified:**
- That Z1T's token embedding runs off the chip. The fetch tool inferred this from a figure caption; read the page before citing it.
- Whether every Z1 coupling is independently programmable. The Z1T page lists 215,904 coupling parameters but about 2.1 million edges, and does not explain the difference. This matters, because Word2Energy needs word-specific couplings. **Raise it as a stated assumption.**
- Coupling range, precision, and the cost of reloading parameters per word. Amico et al. describe changing couplings as expensive, which favours changing *fields* per word over changing *couplings*. This is a design point worth discussing with the supervisor.
- The Yang article's full text (the publisher page needed a login redirect); full connectivity comes from its arXiv abstract.
- Dahl, Tissier and Nikhar were seen through search results only. Read them before citing.
- The remaining references were not opened. My novelty search was brief and does not prove a gap.
- No Lean proof was attempted. The overlap identity is a one-line derivation plus a numerical check, not a formal proof.
