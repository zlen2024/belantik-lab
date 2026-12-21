Status: DRAFT 2 — Steps 0–1 of the proposal guide (assignment + topic narrowing), updated with user answers. HEAD: e31a9e2. Updated: 2026-12-18

Guide followed: `research_proposal_guide_english.md` (Downloads). Items in [brackets] still need an answer. Nothing here is a verified literature gap; Step 2 (search log) has not started. No energy or data-centre figure below is sourced yet, so none is stated.

# Step 0 — The actual assignment (guide §3)

| Item | Answer |
|---|---|
| Level | **PhD** (user, 2026-12-18) |
| Type | Research proposal, Chapters 1–3; title and abstract first |
| Institution, format, length, deadline | [ ] — still needed (abstract word limit, citation style, chapter template, PhD proposal length) |
| Discipline and methods | Computational experiment: machine learning, energy-based models, probabilistic computing. No human participants |
| Supervisor | Chip design, focus on stochastic ML. Chapter 2 should lean on probabilistic/stochastic hardware, not deep NLP |
| Motivating problem | **Energy use of AI compute in data centres**, the same problem Extropic targets. Word2Energy is only the starting point |
| Data and equipment | Laptop (CPU), Modal (project cap USD 9.50, about USD 7.30 used; a PhD would need a new budget), WikiText-103, GoogleNews Word2Vec control, WordNet/SWORDS panels. No physical thermodynamic hardware |
| Ethics | No human subjects. Licences to cite: WikiText-103 (CC-BY-SA), SWORDS (CC-BY-3.0-US), GoogleNews vectors (check terms) |
| Time | [ ] — PhD duration and proposal-defence date |

# Step 1 — Narrow the topic (guide §4)

Broad topic → narrowed:
"AI energy use in data centres" → "AI workloads that map to probabilistic hardware" → "energy-based language representations on probabilistic hardware" → **Word2Energy: per-word Ising energy landscapes learned from corpus co-occurrence, compared with skip-gram under matched data and budget.**

| Dimension | Answer |
|---|---|
| Phenomenon or task | Learning word similarity from co-occurrence with a small discrete energy model per word, as the first testbed for language models that suit probabilistic hardware |
| Object | Six-spin Ising landscape per word (64 exactly enumerable states); vocabulary 150k |
| Context | English, WikiText-103; classical reference first, then THRML simulator, then (later, only if authorised) hardware |
| Aspect | Comparison with SGNS; effect of spin count; cause of the current floor |
| Deliberately excluded from the proposal's claims | Measured Joules or data-centre savings; physical-chip results; Transformer/LLM performance |

## PhD research programme (stages, not all in Chapters 1–3 detail)

1. **Word2Energy**: does a per-word Ising landscape learn similarity, and what limits it? (core of this proposal)
2. **IB2 + Word2Energy**: context-dependent, sense-aware landscape (IB2 is preliminary work: Z1-embeddable, G4-0 passed in simulation, but it loses to classical baselines)
3. **THRML/Torx path**: verify each Word2Energy variant on exact small cases, then in simulator
4. **Toward sequence-level models**: stated as a long-term direction only; no evidence yet

Scope sentence:
> A preregistered computational study of whether per-word Ising energy landscapes learn word similarity under a protocol comparable to small SGNS baselines, as a first testbed for language representations suited to low-energy probabilistic hardware in data centres.

## Honesty constraints for the motivation

- "Data centre AI energy demand is growing" and "Extropic hardware targets lower energy per sample" are **claims that need sourced citations** (Step 2); do not quote figures from memory.
- We measure fidelity and task score in simulation, not energy. The proposal's contribution is hardware-*alignment* and a controlled comparison, so efficiency is a stated motivation and a future test, not a result.
- Preliminary results are a floor (0.000) for six-spin Word2Energy and six-dimensional SGNS, so the RQ is exploratory (feasibility and cause), not "Word2Energy beats SGNS".

## Topic selection filter

| Criterion | Assessment |
|---|---|
| Importance | Plausible (energy cost of AI is a live issue) but must be supported by sources in Step 2 |
| Answerability | Pilot question yes; mechanism and efficiency claims not yet |
| Data access | Good |
| Technical ability | Pipeline, tests, MLflow records exist |
| Time and cost | Cheap at six spins; PhD scale needs a new compute plan |
| Supervisor fit | Good for hardware mapping (IB2/Z1 work); weaker for NLP evaluation, so evaluation choices need justification |
| Ethics | Low |
| Risk | Null results likely at six spins; the proposal must be valid even then (guide §12) |

# Next: Step 2 (literature search, traceable)

Proposed search concepts (to run and log, not yet run):
1. `probabilistic computing` OR `p-bit` OR `Ising machine` OR `thermodynamic computing`
2. `energy-based model` OR `Boltzmann machine` AND (`word embedding` OR `language`)
3. `binary word embeddings` OR `hashing` OR `quantised embeddings`
4. `energy consumption` AND (`data centre` OR `AI`) for the motivation sources
5. Extropic THRML/Torx/X0 documentation and any peer-reviewed or preprint papers

Questions before running it:
1. Institution template and PhD proposal length/deadline?
2. Should the search also cover Transformer-level energy-based work, given the long-term direction?
