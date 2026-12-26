# Word Energy v1 (context) — 5,000 words as Ising energy landscapes
**What it is.** Each word is a field on 48 spins of a simulated Ising model (16 wheels, hub chain K = 1.25). Lower energy between two words = more compatible. 3,892 words have **two valleys**; the sentence picks one. The others have one landscape.

    python word_energy.py                                  # self-check: hash, reference energies, fixed examples
    python word_energy.py bank "they sat by the river"

Needs NumPy only. `word_energy_v1.npz` is 3.03 MB, SHA-256 in `SHA256`; it is not in Git.

**Training.** Fields start from random numbers and are updated only from THRML samples (integer counts). Couplings are fixed. The *targets* come from a teacher (Google News vectors + the project's v3 vectors): meaning is distilled, not discovered. Contexts: WikiText-103. A word gets two valleys if they help on held-out training articles (threshold 0, chosen on 199 development words).

**Results (closed test, 591 words not scored before, same scoring articles as earlier tests, 1 seed; left half of a sentence picks, right half judges; chance .500)**

| Method, words with two valleys (501) | Score |
|---|---|
| Context alone, without the word | **.644** |
| Two plain PCA vectors | **.583** |
| Two valleys, plain cosine without spins | .554 |
| **Two valleys, read from THRML spin counts** | **.553** |
| Two valleys, context from elsewhere in the article | .528 |
| Two valleys from random clusters | .505 |

Human ratings (RAW-C, 530 sentence pairs, an earlier version of the rows): correlation .27; context alone .46; BERT .59.

**Limits**
- Simulator only; never run on a physical chip.
- Plain vectors are more accurate. Use this to study energy landscapes, not as the best embedding.
- The host computes the two clusters, the sentence average, the choice and these energies. The package picks with expected spin counts, not with samples.
- The spin coupling does not add accuracy when reading.
- Averaging two valleys keeps 95% of the static agreement with the teacher.
- Many second valleys are not clean senses. Known failures: `spring`, `bass`, `bar`, `match`.
- "Nearest words" show similar usage, not synonyms.
- Teacher redistribution terms are **not checked**. Do not publish before that is done.
