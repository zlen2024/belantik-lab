# Step 2: Literature matrix (draft 1)

Built from literature that is **already in the project**: `paper/references.bib` (62 entries), `literature/REFERENCES.md`, and full-text reading notes in `notes/LITERATURE_READING_NOTES.md` (13 papers read in full, PDFs in `literature/pdf/`). Nothing here is newly searched or newly claimed. Entries are by bib key; venue details beyond the bib were not re-verified.

Status labels: **Read** = full text read and noted in the project. **Cited** = in the bib, not necessarily read in full.

## A. Word embeddings and the SGNS baseline (supports Word2Energy baselines)

| Key | Role in proposal | Status |
|---|---|---|
| mikolov2013distributed | SGNS definition; baseline arm | Read |
| goldberg2014word2vec | Why input/output vectors are separate; SGNS is not p(c\|w) | Read |
| levy2014neural | SGNS as implicit PMI factorisation; frequency effects | Read |
| press2017using | Tying input/output embeddings; relevant to shared-code arms | Read |
| vilnis2015word, athiwaratkun2017multimodal | Words as distributions (Gaussian baseline family) | Read (Word2GM), Cited |
| camachocollados2018word | Survey: word to sense embeddings | Cited |

## B. Polysemy and sense models (supports IB2 as preliminary work)

| Key | Role | Status |
|---|---|---|
| huang2012improving, reisinger2010multi, neelakantan2014efficient, bartunov2016breaking | Multi-prototype / multi-sense baselines; AdaGram is closest to a sense switch | Read (first, third, fourth), Cited |
| arora2018linear | Word vector as linear mix of senses | Read |
| li2015multisense | Same-dimension control; multi-sense gains small | Read |
| mccarthy2004finding | Predominant sense and frequency | Read |
| dubossarsky2018coming | Controls and pseudoword evaluation; basis of gate design | Read |
| pilehvar2014large, gaustad2001statistical, gale1992work, schutze1998automatic | Pseudowords, classic WSD/discrimination | Cited |
| pilehvar2019wic | Word-in-context probe | Cited |

## C. Energy-based models and training (supports the EBM formulation)

| Key | Role | Status |
|---|---|---|
| lecun2006tutorial | Energy / loss / collapse framework | Cited |
| song2021train | Method choice for EBM training | Cited |
| hinton2002training, hinton2009replicated | Contrastive divergence; undirected model of text (Replicated Softmax) | Cited |
| bowman2016generating, lucas2019dont | Collapse analogies (posterior collapse) | Read, Cited |
| dumoulin2014challenges | Physical implementation of RBMs | Cited |

## D. Sampling and Ising machinery (supports THRML check, IB2)

| Key | Role | Status |
|---|---|---|
| geman1984stochastic, metropolis1953equation, hastings1970monte | Gibbs and MH sampling | Cited |
| gonzalez2011parallel | Parallel (coloured) Gibbs | Cited |
| hukushima1996exchange, geyer1991markov, swendsen1987nonuniversal, houdayer2001cluster, wolff1989collective | Parallel tempering, cluster moves | Cited |
| gelman1992inference, vehtari2021rank | Convergence diagnostics | Cited |
| geweke2004getting, talts2018validating | Sampler correctness tests | Cited |
| choi2008minor, cai2014practical, fisher1959transformations | Embedding into restricted hardware graphs, gadgets | Cited |

## E. Probabilistic / thermodynamic hardware (supports the low-power motivation)

| Key | Role | Status |
|---|---|---|
| amico2026thermalizing | Z1 topology, degree limit, operations | Cited (HTML only, no local PDF) |
| verdon2026framework | Torx / PSC | Cited |
| jelincic2026efficient | Extropic system-level energy claim for diffusion-like models (analysis, not measurement) | Cited |
| aifer2024thermodynamic | Thermodynamic computing, linear algebra | Cited |
| camsari2017stochastic, aadit2022massively, niazi2024training | p-bits, sparse Ising machines, Boltzmann network training | Cited |
| thrml2025, extropic2026z1t0 | THRML library, Z1T-0 repository | Cited |

## F. Methodology and tooling

nosek2018preregistration (preregistration); kingma2015adam; merity2017pointer (WikiText); jax2018github, kidger2021equinox; mlflow; demoura2021lean4, mathlib2020 (Lean checks).

## Gaps (not in the project; need a real, logged search)

1. **Data-centre / AI energy demand.** No source in the bib. Needed for the motivation sentence. Candidates must be found and verified; no figures to be written from memory.
2. **Other embedding families as baselines or context:** GloVe, fastText, contextual models. Absent from the bib.
3. **Compressed, binary or low-bit embeddings.** Absent; closest idea to a 6-spin representation.
4. **Word-embedding evaluation sets** (similarity/relatedness benchmarks) and **WordNet** itself. The panel uses WordNet-derived data but WordNet is not in the bib.
5. **Ising / Boltzmann models applied to language or embeddings** beyond Replicated Softmax.
6. **Energy of conventional hardware for sampling or inference** (independent of Extropic's own claims).
7. **Transformer-level energy-based work** (only if you want the long-term direction covered).

## Reading of the matrix

Strengths: sense models, SGNS theory, controls, samplers and Z1 hardware are well covered. Weakness: the proposal's headline motivation (data-centre energy) and the core object (word embeddings of low dimension) are the thinnest parts. Step 2b should search only these gaps, with a search log (query, date, source, kept/dropped, reason).
