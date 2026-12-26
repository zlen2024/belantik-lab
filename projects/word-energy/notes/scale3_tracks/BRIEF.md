# Shared brief: distil a pretrained teacher into the coupled-spin model, and scale it (26 December 2026)

**User's request (26 Dec 2026):** keep scaling; a pretrained teacher (Word2Vec Google News, RoBERTa, Qwen) is now ALLOWED for this line; study how v2-v4 scaled. This is a separate, clearly labelled DISTILL line. The from-scratch line (sgns_vocab5k_v1) stays as it is and is never described as distilled, or the reverse.

**Goal:** a model with word vectors of much better quality and a larger vocabulary (5k -> 20k -> more), trained by gradients from THRML samples on the strong hub chain, using the teacher as the source of training signal.

**What v2-v4 did (do not repeat silently):** 900 free spins, J = 0; fields copied, projected or regressed from pretrained vectors. The user objected that this is "just a vector" and that couplings were unused. So here couplings must do work in training, J = 0 must fail, and copying teacher vectors into the fields is at most a labelled control or a labelled warm start, never the main result.

**Starting idea (improve or refute it):** the teacher replaces the corpus. Draw positive pairs (w, v) from the teacher's neighbour distribution, e.g. softmax(cos_T(w, .)/tau) over the vocabulary or its top k, negatives from noise, and run the unchanged integer spin rule (`big.py`, arm "reads"). A soft target p can be given to the machine as a random label bit with probability p, so the host still only adds or subtracts counts. Corpus pairs and teacher pairs can be mixed.

**Where we are (V=5,000, D=48, 271 spins, 414 edges, 3 seeds, TEST):** gain (AUC-.5) Word2Vec .098, exact .091, THRML samples .085, no chain .058. MEN .539 / .523 / .508 / .367. Spin-count readout keeps 97% of the gain. Modal cost was about USD 0.27 per chained run of 4.8M positives; about 14 h on this laptop, so full sampled training here is impossible: use arm "surr" (exact moments + modelled count noise; it predicted the THRML result within a few percent) or the exact arm "own" for development.

**Read first (projects/word-energy):** notes/W2E_VOCAB5K_RESULT.md, notes/W2E_MEANING5K_RESULT.md, notes/W2E_SPIN_READ_RESULT.md, experiments/w2e/sgns_vocab5k_v1/{big.py,pipe.py,PROTOCOL.md}, then the notes named in your track.

**Data on disk:** experiments/w2e/sgns_distill_v1/runs/teacher.npz: `words` (first 30,000 of our vocabulary), `gnews` (300D), `v3` (768 fields, RoBERTa2Static distilled with Qwen rankings), `sgns300` (local WikiText-103 Word2Vec), each with an `_ok` mask, float16. Corpus: sgns_vocab5k_v1/runs/data (pipe.Pairs, dev_set).

**Hard rules**
- Exact formulas are for checking and development only; the final gradient must come from THRML samples. State exactly what the host does.
- Fair controls, always: (a) Word2Vec (dot product) student trained on the SAME teacher pairs, D and seeds; (b) PCA/SVD of the teacher to the same D, the cheap classical answer; (c) the teacher itself; (d) J = 0; (e) the from-scratch spin model. If PCA wins, say so.
- Development measures: corpus DEV gain (pipe.dev_set part "dev") and fidelity to the teacher on held-out pairs/words. Do NOT score human benchmarks (MEN, SimLex, WordSim, RG, MC, YP, Rel-122, RW, SimVerb, MTurk); they are reserved for one frozen comparison. NEVER open: part "test" of any experiment, sgns_vocab5k_v1 or spin_read_v1 test files, SemCor, holdout, GATE, PW-EVAL.
- Disk has about 3 GB free: write under 60 MB per track, delete your own temporaries. RAM is short: ALWAYS run Python through `bash .tmp/tracks3/slot.sh "<windows path to script.py>" args` from projects/word-energy (2 at once over all tracks, 300 s limit, runs in experiments/w2e/sgns_vocab5k_v1; set the Bash timeout to 600000 ms), one job at a time per track, under about 700 MB, about a minute each.
- No Modal or other paid service, downloads, uploads, installs, git changes or edits of existing files. Write only in .tmp/tracks3/<X>/ and notes/scale3_tracks/TRACK_<X>.md. Do not stop processes you did not start. Do not spawn agents.
- Label every number exact / surrogate / THRML / inference, with seeds. Report failures and ties plainly. Simulator, not a chip: no speed or energy claims. Unknown facts about Z1: write "tidak diketahui".

**Report (TRACK_<X>.md, at most ~100 lines, Bahasa Melayu with English technical terms):** verdict in one line; table of measurements; ONE recommended recipe with exact parameters; what it costs; risks; what would falsify it. Finish within about 45 minutes. A clear negative result is useful. Your final message: the verdict, the key numbers and the recipe, under 250 words.
