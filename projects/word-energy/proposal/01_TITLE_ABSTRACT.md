Status: DRAFT 6 (English) — title and abstract only; Chapters 1–3 not yet written. HEAD: e31a9e2. Updated: 2026-12-18

# Proposal: Title and Abstract (draft 6, English)

Agreed scope (user, 2026-12-18): **Word2Energy is the thesis core.** IB2 is preliminary work. The planned next stage combines IB2 with Word2Energy. SGNS/Word2Vec are baselines. Numbers come from MLflow and project notes. **[pending]** = running or unmeasured.

## Title

**Word2Energy: Ising Energy Landscapes as Word Representations for Energy-Efficient Probabilistic Hardware, Using THRML**

(Chosen by user 2026-12-18. "Energy-efficient" describes the target hardware class and the motivation, not a result of this work: no energy is measured here. THRML is a simulator, so the title makes no physical-chip claim. The abstract and Chapter 1 must say this and cite a source for the efficiency claim.)

## Abstract (~230 words)

Word embeddings such as Word2Vec store meaning as real-valued vectors, which do not map naturally onto probabilistic hardware that samples discrete spin states. This research proposes Word2Energy, a word representation in which each word is a small Ising energy landscape whose spin states can be enumerated exactly and, later, sampled by hardware-aligned block-Gibbs methods such as THRML. The central question is whether such landscapes can learn word similarity as well as skip-gram with negative sampling (SGNS) under matched data and training budget. Preliminary work comes from IB2, a two-sense Ising selector for context-dependent meaning designed to embed exactly on the Extropic Z1 graph. Its THRML-based training passed a preregistered fidelity gate in simulation (G4-0), but IB2 did not outperform classical baselines on semantic measures. For Word2Energy, a WordNet synonym test on WikiText-103 (150,000-word vocabulary, 91.2% gold coverage) proved sensitive: pretrained Word2Vec reached MRR@10 0.236 against 0.002 for a frequency baseline. Yet six-spin Word2Energy and six-dimensional SGNS both scored 0.000 under matched data and budget, so the source of the floor is unresolved. Larger-dimension SGNS controls are under way [pending]. The proposed work isolates this cause through preregistered controls, tests whether more spins per word are justified, and then combines IB2's sense selection with Word2Energy so that a word's energy landscape depends on context. Each stage is verified on exact small cases before moving from classical reference to THRML simulation. No physical-chip claim is made.

**Keywords:** Word2Energy; energy-based models; Ising model; probabilistic computing; THRML; word embeddings; word sense.

## Proposed structure that follows from this scope

- Objective 1: determine why six-spin Word2Energy and six-dimensional SGNS sit at the floor, and whether more spins fix it (controls: dimension, data exposure, learning rate).
- Objective 2: fair, preregistered comparison of Word2Energy against SGNS and count-based baselines.
- Objective 3: combine IB2 sense selection with Word2Energy (context-dependent landscape). **This is future work: no result exists; IB2 alone currently loses to classical baselines, so the combination must be justified by Objective 1.**
- Objective 4: classical-to-THRML check on small exact cases (THRML for Word2Energy has not been started).

## Open choices

1. Title: settled (see above). Note: THRML for Word2Energy has not been started, so the title states the intended method; the abstract must say so.
2. Institution template, abstract word limit, degree level.
3. Replace the [pending] sentence once SGNS d=50 and d=100 give results.
