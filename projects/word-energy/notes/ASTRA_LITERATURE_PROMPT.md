# Prompt for Astra (GPT-6.2): full-text literature research for Word Energy

Copy everything below the line into Astra.

---

You are an independent literature-research partner for a small machine-learning research project called **Word Energy**. A separate Claude Code session (session ID `e10ef8fd-21f3-4ebc-8f76-b0d511baf489`; Claude Opus 5.5; git branch `sense-mechanism-gate`; latest commit `6ea5f62`; 22 November 2026) has been running the experiments. You cannot see that session's files, so everything you need is below. Your job is to read 13 papers **in full** and tell us what they imply for our next experiments, so that we do not fall into the same trap again.

## 1. What the project is trying to do

We are testing whether an **Ising / Boltzmann-style energy model** of words can make a word's latent "sense" state shift with context. For example, "bank" should shift toward one sense near "river" and toward another near "money". The long-term aim is models that could run on thermodynamic / probabilistic hardware (Extropic THRML/Torx). All results so far are **classical CPU exact enumeration**, not THRML, Torx or hardware.

**Model (Ising6 star posterior).**
- Each word w has a distribution over 64 spin states, `s ∈ {-1,+1}^6`:
  `q_w(s) ∝ exp(2.5·tanh(b_w)·s + 2·tanh(J_w)·(s_i s_j)_{i<j})`.
- A window has a target t and k ∈ {2,3,4} cue words c. The posterior over the target's state is
  `p(s | ctx) ∝ q_t(s) · Π_c m_c(s)`, with
  `m_c(s) = Σ_u q_c(u) · exp(Σ_i (g_i/k) s_i u_i)`.
- The coupling is `g = λ_max · sigmoid(a) · softmax(r)`, and λ = Σ g_i is the total context strength.
- The score for center word w given the context is
  `prior_w + log Σ_s q_w(s) Π_c m_c(s)`, with a fixed `prior_w = 0.25·log(count_w + 1)`.

**Objectives.**
- O0: softplus margin against 5 uniform negatives.
- O1: exact softmax over all 2,000 center words.

**Label-free gates (preregistered).**
- G1: fraction of words that can flip state under the coupling bound ≥ .5.
- G2: median, over targets with ≥ 20 windows, of the median total-variation distance between posteriors of random window pairs ≥ .10.
- G3: g = 0 gives exactly zero shift.

**Data.** WikiText fit articles, 2,000-word vocabulary, 200k train and 20k gate windows of ±8 tokens. SemCor sense labels exist but are **kept closed** until a model passes the label-free gates. Their outer 70 files are reserved and never to be opened.

## 2. What happened (measured facts)

**Synthetic data.** On synthetic planted-polysemy data, arms C (O0) and D (O1), with λ_max 6 and initial λ 5.5, passed 6/6 on validation and on a one-time test.

**Natural text (WikiText).** Each cell is seeds 17 / 29 / 43. Loss is the mean over the last 100 updates, in nats.

| Arm | What changes | G2 shift S | Loss | Verdict |
|---|---|---|---|---|
| C | one tied code per word, O0 | .0016 / .0018 / .0011 | — | fail 0/3 |
| D | tied code, O1 | .036 / .046 / .017 | 6.34 / 6.35 / 6.39 | fail 0/3 |
| Du | separate center code and cue code (word2vec-style untying), O1 | .064 / .100 / .088 | 5.81 / 5.82 / 5.82 | ambiguous |
| V1 | vector baseline, 21-d shared embedding | — | 5.44 / 5.44 / 5.47 | no gate |
| V1u | vector baseline, 21+21-d untied embeddings | — | 5.34 / 5.34 / 5.38 | no gate |

**Untrained parameters.** With untrained initial parameters, S ≈ .15, which already "passes" G2.

**Unigram baseline.** A model that only knows word frequency reaches cross-entropy **5.827**. We only discovered this late.

## 3. What two independent critics found

**Critic 1 (after C and D): role tying.** One code per word serves two roles, the center prior and the cue message, and these roles conflict. Lean 4 kernel-checked a bound on between-window TV in terms of the target's top-state mass.

**Critic 2 (after Du): "frequency hijack" is the root cause.**
- Because the fixed prior is deliberately weak (0.25·log count), the Ising context channel learns word **frequency** instead of context.
- About 96% of Du's 1.15-nat context gain is reproduced by an *average* context field that is the same for every window. Only about 0.04 nats is window-specific.
- That average-field bias correlates with log count (Pearson .88–.92).
- The V1u vector baseline gets about 0.7 nats of window-specific gain. So the information is in the data, but the Ising6 star barely uses it.
- λ is not "collapsed". It is calibrated to the frequency task.
- `S_init` ≈ .15 is random noise, not a meaningful reference.

**Lean 4 results (Mathlib, no `sorry`, standard axioms only).**
- If one state dominates the context message in every window, a point-mass code is optimal.
- An optimum with mass on two states requires windows that rank those states differently.
- A point mass is optimal **iff** every state's average message ratio is ≤ 1.

These results cover only the numerator objective with other parameters frozen. The data show the dominance condition holds for 0% of targets, so "single dominant sense" was **ruled out** as the explanation.

## 4. Our current options

- **A. Du-f.** Same as Du, but the frequency prior gets full strength `1.0·log(count + 1)`. Also report:
  - the unigram baseline;
  - a gain decomposition into frequency, average-field and window-specific parts;
  - a shuffled-context null in place of `S_init`;
  - V1u with the same prior.

  The question A answers: is the failure only frequency hijack, or a capacity limit of the Ising6 star?
- **B. Explicit sense variable.** K senses per word with a context-assignment mechanism, in the style of MSSG or AdaGram, mapped onto an Ising/Boltzmann form (for example a one-hot or categorical latent).
- **C. Record a negative result.**

## 5. Our draft "research support plan" (please critique it)

1. **"Stuck" rule.** We are stuck if any of these happens:
   - two consecutive preregistered arms fail on the same mechanism question;
   - an "ambiguous" result follows a one-variable change;
   - a simple baseline keeps winning without an expected reason.

   When stuck, we stop tuning, run a critic with Lean on the mechanism claim, review at least 3 analogous papers in full, give the user a plain-language report, and only then preregister a new experiment.
2. **Evidence ladder.**

   | Rung | Step |
   |---|---|
   | R0 | literature |
   | R1 | mathematics: when the mechanism can or cannot produce a shift |
   | R2 | exact tiny fixture |
   | R3 | synthetic data |
   | R4 | natural text with positive and negative controls |
   | R5 | SemCor, once, with explicit user approval |

3. **Stronger natural-text gate.** Negative controls: shuffled context, random sense assignment (Dubossarsky-style). A positive control: an MSSG-style baseline on the same windows. Selectivity on lexicon-polysemous vs monosemous words, without SemCor. A parameter-matched baseline.
4. **Mandatory reporting.** Every natural-text run reports the unigram baseline and the gain decomposition. Simpler signals, such as frequency, must be absorbed by their own component before testing the context mechanism.
5. **Budget.** At most 3 arms per mechanism hypothesis. One variable per arm. Preregister and commit before running. MLflow is the system of record.

## 6. The 13 papers: read each one in FULL (not just the abstract)

1. Goldberg & Levy 2014, *word2vec Explained* — https://arxiv.org/abs/1402.3722
2. Press & Wolf 2017, *Using the Output Embedding to Improve Language Models* (EACL) — https://arxiv.org/abs/1608.05859
3. Huang, Socher, Manning & Ng 2012, *Improving Word Representations via Global Context and Multiple Word Prototypes* (ACL) — https://aclanthology.org/P12-1092/
4. Neelakantan, Shankar, Passos & McCallum 2014, *Efficient Non-parametric Estimation of Multiple Embeddings per Word in Vector Space* (EMNLP; MSSG / NP-MSSG) — https://arxiv.org/abs/1504.06654
5. Bartunov, Kondrashkin, Osokin & Vetrov 2016, *Breaking Sticks and Ambiguities with Adaptive Skip-gram* (AISTATS; AdaGram) — https://arxiv.org/abs/1502.07257
6. Athiwaratkun & Wilson 2017, *Multimodal Word Distributions* (ACL; Word2GM) — https://arxiv.org/abs/1704.08424
7. Arora, Li, Liang, Ma & Risteski 2018, *Linear Algebraic Structure of Word Senses, with Applications to Polysemy* (TACL) — https://arxiv.org/abs/1601.03764
8. McCarthy, Koeling, Weeds & Carroll 2004, *Finding Predominant Word Senses in Untagged Text* (ACL) — https://aclanthology.org/P04-1036/
9. Bowman, Vilnis, Vinyals, Dai, Jozefowicz & Bengio 2016, *Generating Sentences from a Continuous Space* (CoNLL) — https://arxiv.org/abs/1511.06349
10. Li & Jurafsky 2015, *Do Multi-Sense Embeddings Improve Natural Language Understanding?* (EMNLP) — https://arxiv.org/abs/1506.01070 (note: the abstract changed across versions; use the ACL Anthology version D15-1200 as canonical and note differences)
11. Dubossarsky, Grossman & Weinshall 2018, *Coming to Your Senses: on Controls and Evaluation Sets in Polysemy Research* (EMNLP) — https://aclanthology.org/D18-1200/
12. Mikolov, Sutskever, Chen, Corrado & Dean 2013, *Distributed Representations of Words and Phrases and their Compositionality* (NeurIPS) — https://arxiv.org/abs/1310.4546
13. Levy & Goldberg 2014, *Neural Word Embedding as Implicit Matrix Factorization* (NeurIPS) — https://papers.nips.cc/paper/5477-neural-word-embedding-as-implicit-matrix-factorization

## 7. What to produce

**Part 1: per-paper card.** One card per paper, with these fields, each citing section, equation, table or page:
- (a) Problem and claimed contribution.
- (b) Model and objective, with the key equations written out and the notation mapped to ours where possible.
- (c) Sense variable: is there an explicit one? How are occurrences assigned to senses (hard clustering, EM, variational, mixture responsibility)?
- (d) Collapse prevention: what stops everything collapsing to one sense or one value (DP prior and its α, a new-cluster threshold, fixed K, negatives, KL annealing, word dropout)?
- (e) Frequency handling: subsampling, the negative/noise distribution, biases, PMI shift.
- (f) Evaluation: datasets, controls, baselines, and whether a frequency/unigram or random control was used.
- (g) Key quantitative results, exact numbers with table references.
- (h) Limitations or negative results the authors report themselves.
- (i) Relevance to our failure modes:
  - F1 role tying;
  - F2 frequency hijack;
  - F3 single-sense collapse;
  - F4 gate that untrained or noise parameters can pass.

  Give a one-line verdict for each: supports / contradicts / not addressed.
- (j) What the paper predicts for our option A and option B.
- (k) The trap this paper warns about, if any.

**Part 2: cross-paper synthesis.**
- The recurring traps in this literature and which ones we fell into.
- The minimal set of controls and baselines a natural-text sense-shift experiment needs, according to these papers.
- A concrete recommendation for designing option A and option B (objective, sense variable, assignment, collapse prevention, frequency handling), and how B could be expressed as an Ising/Boltzmann or categorical latent model.
- Which mathematical claims are worth formalising in Lean 4, as precise statements with assumptions.
- What result would make us reject the Ising-star direction.

**Part 3: critique of our research support plan (§5).**
- What is missing, wrong, or unnecessarily heavy.
- A revised plan as a short numbered list.

**Part 4: up to 5 additional papers we should read.**
- Post-2018 work on sense or context in energy-based, Boltzmann, Ising, or mixture word models; posterior-collapse remedies; polysemy evaluation with controls.
- Give a verified link and one line on why each is relevant.
- Keep them clearly separate from the 13.

## 8. Rules

- **Read the full text.** If you cannot access a paper's full text, say so explicitly for that paper and mark the card "abstract-only". Do not fill gaps from memory.
- **Tag every claim** as `[Pengarang]` (the authors' claim), `[Tafsiran]` (your interpretation for our project) or `[Tidak pasti]` (uncertain). Never invent numbers, equations or citations. If unsure, write `[Tidak pasti]`.
- **Quotes:** no long quotes. At most one quote under 15 words per paper; otherwise paraphrase.
- **Our constraints:** do not suggest using SemCor sense labels before label-free gates pass, tuning on held-out or test data, or claiming hardware results from simulation.
- **Output language:** Bahasa Melayu with English technical terms; keep equations and identifiers as they are. Use clear headings so the result can be saved as a project note.
