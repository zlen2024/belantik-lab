# P2 frozen before any score (2026-12-27)
- Template: `The meaning of the word X is`. Causal model, so only `The meaning of the word X` is computed. Vector = hidden state at the LAST sub-token of X.
- Layers 7, 14, 21 = output after that many blocks (no final norm). No other layer, template or pooling is scored.
- Processing (as teacher_default / tea.py): unit rows -> centre -> unit; mix by concatenation; centre, PCA-300, power .5, unit. Score = Spearman of centred cosine; DEV = mean of MTurk-287 and SimVerb-dev.
- Stage 1: DEV rows only (centre and PCA fitted on those rows, for new AND old). KILL if best of the three layers alone < 49.2.
- Stage 2: all 30,168 rows; 6 candidates = layer {7,14,21} x weight {.5,1}, added to gnews 1 + v3 1 + wide .7. Chosen teacher = best DEV mean.
- PASS: OOB (2,000 resamples, seed 0: choose best of 6 in-bag, new - old on out-of-bag pairs) 95% CI lower bound > 0, AND chosen teacher's MTurk and SimVerb each drop <= 1 point.
- No-v3 family: same 6 without v3, same rule against old teacher; also reported against old teacher without v3. Reported separately; cannot rescue the main family.
