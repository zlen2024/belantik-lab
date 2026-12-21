# Model progress as of 2026-12-21

Historical development benchmark, 60 synonym anchors, full-vocabulary MRR@10. These comparisons use repeatedly evaluated development data and should not be treated as blinded test evidence.

| Checkpoint / reference | MRR@10 | Source |
|---|---:|---|
| Word2Vec 300 | .18157 | Word2Vec scale record |
| E1-D Wide | .18272 | E1 scale |
| E1-R | .19124 | masked-frame rank |
| Wikilex V1 | .20079 | Wiktionary lexical supervision |
| Wikilex V2 validation-selected primary | .19315 | rank-aware loss |
| Wikilex V2 seed 29 descriptive | .20386 | secondary seed; selection on historical score would be adaptive |

**Current primary checkpoint:** Wikilex V1, 149459 × 900 unary field weights, SHA-256 f7d1cee84b4f6171ed2bb798dd93ffe18382b6feaf7cd80e537f871c516a49a8. V2 is retained for audit, not promoted. The .50 objective remains open. The field-only mapping uses an ideal degree-zero Z1 lattice, with local THRML one-pair parity checks. Physical deployment is unverified.

- [E1 rank result](../../projects/word-energy/notes/W2E_E1_RANK_RESULT.md)
- [Lexical supervision result](../../projects/word-energy/notes/W2E_E1_LEXICAL_RESULT.md)
- [Wikilex V1 result](../../projects/word-energy/notes/W2E_WIKILEX_RESULT.md)
- [Wikilex V2 result](../../projects/word-energy/notes/W2E_WIKILEX_V2_RESULT.md)

Next research direction discussed in the archive is a bounded context-informed shared residual experiment, with strict lexical-family exclusions, matched shuffled-context control, and validation selection before historical scoring. It has not been run.
