---
title: Word2Energy, balik kepada coupling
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
  - projects/word-energy/notes/W2E_V4_FINAL_RESULT.md
  - projects/word-energy/word_energy/ising_selector_b.py
  - projects/word-energy/scripts/w2e_z1_layout.py
---

## Prompt

`W2E_BALIK_KE_COUPLING.md` proposes bringing coupling back into Word2Energy. It is a proposal; nothing has been trained. Read `AGENT.md` first, then the listed files. Write the review in Bahasa Melayu with English technical terms.

Please check:

1. **§3, claims 1 and 2.** Is a selector coupled only to leaves exactly a mixture of two independent-spin models? Is IB2 with clamped cues exactly computable at about `2 × k × 64`?
2. **§5.2.** Is the log-overlap identity with a shared `J` correct, and does it reduce to the v2 to v4 score at `J = 0`? Is one shared `J` too restrictive to carry word meaning?
3. **§5.1.** Is the count of 6,384 legal edges in a dense 30 × 30 block correct? Is a native-edge layout realistic, given the unverified limit on independent couplings?
4. **§6.** Are the controls strong enough to separate "coupling helps" from "more parameters help" or "context helps"? Is there a cheaper first experiment?

Out of scope: training, cloud runs and editing the listed files. Do not open SemCor, holdout, GATE or PW-EVAL data.

## Review

## Response
