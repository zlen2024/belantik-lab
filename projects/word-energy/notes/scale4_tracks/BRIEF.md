# Shared brief: sentence context must move the word's energy landscape
Read first: `notes/W2E_CONTEXT_PLAN.md` (the plan; its section 8 defines tracks A-F), then `.tmp/tracks4/plan/probe3.py` (working DEV panel, ladder, shared-hub and rival code; copy what you need). Paths are relative to C:/Users/MuhamadDanielHakimiB/Desktop/master/projects/word-energy. Date: 26 December 2026.

**The deciding question.** With wheels split by hand using the true senses, the ladder scores mean AUC .779 (host gate .767, shared hub K=0 .737, vector addition .702, two PCA vectors .847). With the present table it scores .503 on SENSE. Can training WITHOUT sense labels find the sense blocks?

**Tracks.** A recipe from raw occurrences; B sampler; C clean panel; D rivals; E valleys; F critic, Lean, CoInCo coverage; **G recipe with a teacher target** (added): for an occurrence of w with context c, the Google News teacher proposes target words that fit c (for example the nearest teacher words to the pooled context that are also within the top neighbours of w), and the ladder learns S(v|w,c). The teacher never sees which original word was there. A and G are independent attempts at the same goal; do not copy each other, use the same metrics.

**Rules**
- Only write in `.tmp/tracks4/<X>/` (max 60 MB; disk has 3 GB left) and `notes/scale4_tracks/TRACK_<X>.md` (at most 110 lines, Bahasa Melayu with English technical terms). No commits, downloads, Modal, installs, or subagents. Do not edit other files.
- Run heavy Python only through `bash .tmp/tracks4/slot.sh <absolute Windows path of script> args` (max 4 jobs over all tracks, 300 s each, 2 threads, under 900 MB each; one job at a time per track). Scripts longer than 300 s must be split. Do not wait on idle background jobs; run in the foreground.
- FORBIDDEN to open: data/semcor, any holdout, GATE, PW-EVAL, eval_* files, `judge_test_*`, `tok_test*`, `stream_test*`, human judgments of CoInCo, SWORDS, WiC or ALaSca.
- True pseudo-word identities may be used ONLY to score, never to train, initialise or choose negatives. Any oracle use must be labelled ORACLE.
- Metrics: SENSE (true sense v other sense), TOPIC (true sense v words that only match the context), M = mean; bootstrap unit = pseudo-word pair; report seeds. Always include context shuffled and no context. Say whether a setting was chosen on the same data it is scored on.
- Label every number [measured] / [inferred] and exact / surrogate / THRML. Report losses plainly. A kill verdict is a useful result.
- Time limit 40 minutes. Final message: at most 250 words in English: verdict, key table, recipe or decision, what is not verified, file paths.
