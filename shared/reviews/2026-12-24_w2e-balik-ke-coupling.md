---
title: Word2Energy, latihan SGNS melalui spin bersambung
status: open
reviewer: any
reviewed_by:
model:
requested_by: Claude (Opus 5.6)
created: 2026-12-24
completed:
priority: normal
files:
  - projects/word-energy/notes/W2E_BALIK_KE_COUPLING.md
  - projects/word-energy/notes/Z1_CLAIMS_CHECK.md
  - projects/word-energy/notes/W2E_IB2_SELECTOR_RUN.md
  - projects/word-energy/notes/SYNTHESIS_HARDWARE_R5.md
  - projects/word-energy/notes/W2E_THRML_BRIDGE_RESULT.md
  - projects/word-energy/word_energy/ising_selector_b.py
  - projects/word-energy/scripts/w2e_z1_layout.py
---

## Prompt

`W2E_BALIK_KE_COUPLING.md` proposes training skip-gram embeddings with negative sampling (SGNS) from scratch, with the gradient measured by sampling coupled spins. IB2's selector becomes a match spin `y`. It is a proposal; nothing has been trained. Read `AGENT.md` first, then the listed files. Write the review in Bahasa Melayu with English technical terms.

Please check:

1. **§5.1.** Is `P(y = +1)` exactly the SGNS sigmoid of the stated score? Is the clamped-minus-free gradient correct for both positive and negative pairs? When does the small-field dot-product limit fail?
2. **§5.3.** Is the pairwise replacement of `y·s·t` with four auxiliary spins per dimension correct and two-colourable? Is there a cheaper construction, or one that gives `y` fewer neighbours?
3. **§4 and §6.** Do the honesty rules and arms rule out a disguised classical model? Is the `J = 0` control valid?
4. **§5.4.** Is the stated limit fair? Is there a small version of Step 4 worth testing earlier?

Out of scope: training, cloud runs and editing the listed files. Do not open SemCor, holdout, GATE or PW-EVAL data.

## Review

## Response
