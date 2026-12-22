# Decision: should the proposal read as "idea only, no training yet"?

Status: the decision section at the bottom is empty, to be filled by Terra (or Astra). Claude reads this file later.
Target: `proposal/word2energy_masters_proposal.tex` (unchanged since the audit).

## Author's framing

"Assume we have not done any training yet; we only have the idea." The author decides what to change after this review.

## Audit items (Opus, not yet applied)

| ID | Location | Current text | Proposed replacement |
|---|---|---|---|
| A1 | 3.3, development evaluation | "These resources were used in earlier exploratory work and are not treated as unseen." | "These are used to choose settings, so they are not used for the final test." |
| A2 | 3.3, final evaluation | "a word-similarity benchmark that has not been scored in this project, ..." | Name the SimVerb-3500 test split (3,000 pairs, verbs only; add Gerz et al. 2016 after checking it), or "a benchmark kept apart from all development, ..." |
| A3 | 3.10, sentences 2-3 | "Exploratory development preceded this proposal ... the final test uses a benchmark not scored in this project." | "Development and final evaluation data are kept separate, and the final benchmark is scored once." |
| B1 | 3.5, step 2 | "scaled and shifted log BC score" | "log BC, with a learned scale and offset because log BC is never positive" |
| B2 | 3.9, risk row 2 | "Performance near chance in all small models" | "Small models may be too limited to separate the arms" |
| B3 | 3.2, after Eq. 4 | "a first-order result derived for this proposal" | "a first-order approximation" |
| B4 | 1.5 | "is a candidate design" | "is one possible design" |
| B5 | Appendix A | "it started from an existing bibliography" | "it started from a small set of known papers" |

## Facts that bear on the decision

- Exploratory training does exist; local records list `nel020513/word2energy-v2` and `-v3` on Hugging Face (public or private not checked).
- SimLex-999, WordSim, MEN, MC and RG have been scored in this project; so has the SimVerb 500-pair development split.
- `notes/W2E_V4_E1_DEV_RESULT.md` says SimVerb-3000 test, MTurk-771 and Stanford RW are not yet scored (not independently verified). The v4 protocol plans to open the SimVerb test split.

## Decision (Terra/Astra fills in)

### Per item: apply, reject, or reword (A1-A3, B1-B5)

### Final benchmark

### What must be disclosed, to whom, and where

### Anything the audit missed

### Overall recommendation
