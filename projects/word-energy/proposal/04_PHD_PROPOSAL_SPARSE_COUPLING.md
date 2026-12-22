# PhD research proposal — working draft

**Title:** Word2Energy: Word Representations under Sparse-Coupling Constraints in Probabilistic Hardware, Using THRML

**Status:** Research draft, 22 December 2026. The study plan is proposed, while preliminary findings are labelled as observations. Institutional format, enrolment details, supervisor approval, resources, target datasets and the final evaluation protocol remain to be confirmed. The previous IB2 paper and earlier proposal drafts remain historical records. This draft follows the supplied proposal-development guide. It does not establish a universal literature gap or claim a physical-chip result.

## Abstract

Probabilistic hardware can implement Ising models on physical graphs with restricted connectivity. A language representation intended for such a substrate must address graph degree, physical placement, parameter programming and readout, in addition to semantic quality. This proposal studies Word2Energy, a family of word representations based on Ising energy functions, and asks how sparsity and implementation choices affect semantic retrieval and simulator fidelity. The present v3 checkpoint assigns 900 independent binary spins to each of 149,459 words and compares distributions using an exact log-Bhattacharyya overlap. Its ideal occupied graph has degree zero, but full-vocabulary retrieval and backend feasibility remain open. In exploratory results on a repeatedly consulted 60-anchor development panel, the v3 checkpoint obtained MRR@10 0.28553, a local Word2Vec 300 baseline 0.18157, and a RoBERTa-derived static control 0.26993. These figures reflect different initialization and supervision and cannot isolate an Ising advantage. A single post hoc THRML pair agreed with the exact reference within estimated sampling uncertainty. The proposed work will test controlled capacity and coupling choices, compare against matched baselines on newly isolated evaluation data, and quantify simulator-to-exact agreement and end-to-end resource requirements. A contextual extension informed by the earlier IB2 selector is conditional on a graph and evaluation specification. The work targets mapping and scientific understanding; it does not claim measured chip performance or energy savings.

**Keywords:** Ising models; word embeddings; sparse coupling; probabilistic hardware; THRML; lexical retrieval; knowledge distillation.

# Chapter 1 — Introduction

## 1.1 Background

Word representations support language retrieval and serve as inputs to broader language systems. Skip-gram with negative sampling (SGNS) learns vector representations from local word-context statistics [1]. Ising energy-based models instead define a distribution over binary states through local fields and interactions. Probabilistic devices can implement some such models directly, subject to the actual connectivity and programmable parameters of their substrate [2, 3].

Extropic describes Z1 as having a fixed sparse coupling graph with up to 16 neighbors per p-bit [2]. This is a physical connectivity constraint on each p-bit. The dimension of a vector alone does not specify whether an operation fits: the required computational graph, placement, scheduling, memory and readout must also be considered. THRML is a software simulator and a useful environment for comparing hardware-aligned sampling with an exact reference [3].

## 1.2 Problem statement

Word2Energy v3 demonstrates an analytically tractable representation with no pairwise couplings between occupied spins. Its classical exact retrieval results and one-pair simulator check are encouraging preliminary evidence, but they do not establish that complete retrieval is executable or advantageous on a particular probabilistic backend. A degree-zero word graph alone leaves open initialization, programming, unused-site isolation, finite precision, normalization, repeated sampling, aggregation and vocabulary-scale readout. The research problem is to determine what semantic quality and implementation cost can be achieved under explicitly specified sparse graph and backend constraints, and which bottlenecks move to the host or memory system.

The current small WordNet-derived panel has been repeatedly inspected. V3 and Word2Vec differ in data, initialization and teacher supervision. Therefore current point scores are exploratory and do not provide a controlled estimate of the causal effect of Ising representation, coupling sparsity or distillation.

## 1.3 Aim and research questions

**Aim:** develop and assess word representations and retrieval procedures whose graph and operations are specified for sparse probabilistic backends.

1. **RQ1 — Representation and semantics:** Under matched corpus, vocabulary, data splits, exposure and clearly reported parameter budgets, how do Word2Energy representations compare with SGNS, an exact quadratic-distance control and teacher-derived static vectors on lexical retrieval?
2. **RQ2 — Sparsity and capacity:** How do number of spins, coupling topology, degree and field precision affect semantic quality and required resources? What portion of a complete retrieval pipeline is implementable within the selected graph constraints?
3. **RQ3 — Simulator fidelity:** To what extent do THRML sample-based observables and overlap estimates agree with exact references, accounting for Monte Carlo uncertainty and total sampling/host costs?
4. **RQ4 — Contextual extension:** Can a bounded, graph-compatible selector condition word representations on context while improving a prespecified sense-sensitive task relative to matched classical and sparse controls?

RQ4 is contingent on a separate design and does not presume success. The investigation concerns a specific set of tasks and hardware assumptions. Negative results and failed mappings are informative outcomes.

## 1.4 Objectives and contributions

- Specify the model, graph, readout and execution boundary in a form reproducible by independent researchers.
- Run matched classical baselines and controlled spin, degree and precision studies, reporting uncertainty and compute.
- Establish exact small-case references and evaluate THRML sampling, including failures, calibration and end-to-end costs.
- Where feasible, develop a contextual selector and compare it on an independently specified context-sensitive benchmark.
- Produce auditable checkpoints, code, experiment manifests and a map of remaining backend requirements.

The anticipated contribution is a tested methodology and empirical characterization under chosen constraints, not a guarantee of improved accuracy, speed or energy efficiency.

## 1.5 Scope and definitions

The initial task is English static word-level lexical retrieval. An Ising spin takes values ±1. A coupling is an interaction between two spins; degree counts neighbors of one spin. A field is its unary bias. A representation can have many spins while each has low degree. Context-dependent sense selection is a separate proposed extension. Simulators and physical devices are distinct execution environments. The intended Z1 graph is a hardware target, not evidence of measured execution.

# Chapter 2 — Literature review

## 2.1 Static embeddings and distributional learning

SGNS learns relationships through a word-context prediction objective [1]. Static vectors are strong low-cost baselines but combine contextual uses into one representation. Their dimensionality, training budget, corpus and negative sampling must be reported, especially when comparing with an energy model. Distributional representations can also capture topical association, so synonym retrieval alone does not measure all aspects of meaning.

## 2.2 Contextual teachers and lexical supervision

Gupta and Jaggi show how contextual models can train static embeddings [4]. Their results motivate a teacher-derived static control, not an assumption that distillation always transfers equally to an Ising readout. Lexical-substitution work uses context and model-generated candidates [5]. Teacher outputs can bring external knowledge, including unknown benchmark exposure, and their contribution must be separated from the student's architecture. The Word2Energy v3 teacher is a Qwen-generated ranking fused with a RoBERTa-derived static tail, not Qwen alone.

## 2.3 Energy models and sampling

An EBM specifies an energy whose low values favor configurations. Training choices and negative-sample handling affect the learned landscape [6]. An Ising model permits exact analysis for special structures and small systems, while general coupled systems require approximate methods. Sampling accuracy must be measured against a reference when available. Proofs of mathematical identities establish their stated assumptions, not the accuracy of a software or hardware execution.

## 2.4 Sparse probabilistic hardware and mapping

Z1's advertised fixed graph constrains possible couplings [2]. Sparse physical connectivity does not make dense computation impossible in principle; embedding, auxiliary variables, time-multiplexing or hybrid host operations may implement parts of it at additional cost. These choices alter resource requirements and must be evaluated end-to-end. The THRML project provides simulation tools [3]. A separate 250-MTJ prototype integrated with FPGA illustrates a different probabilistic-hardware architecture and motivates backend-specific validation rather than transferring Z1 assumptions unchanged [7].

## 2.5 Existing results and remaining uncertainty

Six-spin Word2Energy and six-dimensional SGNS both scored 0.000 on the historical panel under an earlier matched experimental configuration [R1]. This did not identify the cause of the floor. Subsequent v2 and v3 results show higher point estimates, but introduced substantial changes in capacity, initialization and supervision [R2–R4]. Therefore neither the source of the change nor the effect of sparse coupling is isolated. The earlier IB2 program supplies selector and sampler studies, including a G4-0 simulator fidelity pass under its own protocol [R5], while its semantic advantage was not established. Those results concern a different architecture.

A targeted review of sparse embeddings, probabilistic hardware mappings, quantization and contextual retrieval remains necessary before claiming novelty. The existing literature matrix and bibliography provide a starting point, not an exhaustive systematic review.

# Chapter 3 — Methodology

## 3.1 Design and model

Use a quantitative computational study with preregistered configurations, matched controls and independent held-out evaluation. For word w, define spins s_i ∈ {−1,+1}, fields h_w,i and permitted couplings J_w,ij. With inverse temperature β=1,

E_w(s) = −Σ_i h_w,i s_i − Σ_(i,j) J_w,ij s_i s_j.

For v3 all J_w,ij are zero. The partition function is Z(h)=∏_i 2 cosh(h_i). The pair score is S(a,b)=log Z((h_a+h_b)/2)−[log Z(h_a)+log Z(h_b)]/2. This is symmetric and equals the log Bhattacharyya coefficient for the two independent-spin distributions. Larger values indicate greater overlap, with zero for identical distributions. It is a similarity score, not a calibrated synonym probability. A sampled readout needs its own estimator and error audit.

## 3.2 Alignment matrix

| Question | Manipulation / comparison | Primary observations | Interpretation boundary |
|---|---|---|---|
| RQ1 | Word2Energy vs SGNS, quadratic and static-teacher controls under matched conditions | MRR@10, hit@10, uncertainty, per-query failures | Teacher knowledge and model architecture separated by controls |
| RQ2 | Spin count, topology, maximum degree, quantization and mapping budget | Semantic scores, edge count, occupied sites, required host operations, programming and memory | Isolate one design factor where possible; report occupancy and full workflow |
| RQ3 | Exact enumeration/analytic reference vs THRML | Marginal and score error, calibrated intervals, ESS or effective sample size, failures, wall time | Simulator is not hardware; exact small fixtures first |
| RQ4 | Selector-augmented vs matched non-contextual and classical sense baselines | Context-sensitive scores and uncertainty on held-out tasks | Conditional on a prespecified graph and task |

## 3.3 Data, splits and leakage

Use English WikiText-103 as a starting training corpus [8], with document-level split manifests and content hashes. Identify candidate external lexical and context-sensitive datasets after checking licences, task suitability, vocabulary coverage and overlap. Establish source, frequency and family disjointness where applicable, identify pretrained model provenance, and report what cannot be verified. Reserve fresh final test sets before selecting settings; development sets already used in the project remain exploratory. Do not inspect or tune on reserved evaluation examples until their conditions are frozen. Report out-of-vocabulary handling, excluded queries and original gold coverage rather than silently restricting the population.

## 3.4 Baselines, controls and budgets

Compare locally trained SGNS with suitable dimensions under the same corpus, splits, preprocessing, vocabulary and stated token/update budget. Include a separately labelled pretrained Word2Vec reference and RoBERTa-derived static baseline [4]. Match supervision when testing architecture: a quadratic or cosine control should receive the same teacher rankings and optimization data as the energy student. Include shuffled-label or random-teacher control where informative. Document parameter count, precision, memory footprint, GPU/CPU time and candidates scored. External pretrained knowledge makes raw comparisons descriptive unless matched.

## 3.5 Experiments and evaluation

Start with exact functional tests on small graphs. Prespecify primary task and candidate universe, rank cutoff, tie handling, OOV rules, primary comparison, family-cluster uncertainty, seed count, and stopping rule before running each study. Use MRR@10 and hit@10 alongside coverage and failure examples. Use multiple independent seeds where training is stochastic; three seeds are a starting feasibility budget, not a proof of power. Estimate uncertainty using paired query/family resampling, and explicitly account for correlated targets. Determine sample size from a pilot precision analysis without exposing final-test labels. Report all selected and unsuccessful arms.

On hardware mapping, independently vary spin count and degree, then check layout and couplings actually programmable by the selected backend. Record topology, graph size, field/coupling resolution, temperature, update and readout protocol, and host requirements. Validate sampled marginals and overlap estimates against exact values on fixed fixtures before scaling. If a real backend becomes available, secure access and document configuration before interpreting results.

## 3.6 Reproducibility and limitations

Save source revisions, data hashes, code version, dirty-tree state, configs, seed, model hashes, full selected metrics, failed jobs and simulator/hardware execution tier in MLflow and an accessible manifest. Keep a clear chronology of exploratory development versus frozen final evaluation. Review data and model licences before distribution, and establish institutional ethics and data-management requirements. No human participants are planned. Compute resources, physical backend access, project duration and institutional approval are to be confirmed with the supervisor.

## 3.7 Proposed stages and decisions

1. Verify source model, data lineage and graph definition; review sparse graph and semantic evaluation literature.
2. Freeze a matched classical benchmark and acquire any new licensed datasets.
3. Run controlled representation/capacity and supervision comparisons, with multiple seeds and error analysis.
4. Validate exact-to-THRML sampling and quantify full pipeline resources.
5. If justified, preregister a context-aware IB2-inspired extension and evaluate independently.
6. If backend access is secured, run small calibration cases followed by an approved hardware study.

Sequence and duration are proposals, not scheduled commitments. Lack of hardware access still permits completion of the exact/simulator study.

# References

[1] Mikolov, Sutskever, Chen, Corrado and Dean. “Distributed Representations of Words and Phrases and their Compositionality.” 2013. https://arxiv.org/abs/1310.4546

[2] Extropic. “Z1T: Transformer-like models for Z1.” Hardware description. https://extropic.ai/writing/z1t/

[3] Extropic AI. THRML software repository. https://github.com/Extropic-AI/thrml

[4] Gupta and Jaggi. “Obtaining Better Static Word Embeddings Using Contextual Embedding Models.” ACL-IJCNLP 2021. https://aclanthology.org/2021.acl-long.408/

[5] Wada, Baldwin and Lau. “Unsupervised Lexical Simplification with Context Augmentation.” Findings of EMNLP 2023. https://aclanthology.org/2023.findings-emnlp.627/

[6] Song and Kingma. “How to Train Your Energy-Based Models.” 2021. https://arxiv.org/abs/2101.03288

[7] Yang et al. “250 magnetic tunnel junctions-based probabilistic Ising machine.” Nature Communications 17, 5368 (2026). https://www.nature.com/articles/s41467-026-72020-8

[8] Merity et al. “Pointer Sentinel Mixture Models.” 2017. https://arxiv.org/abs/1609.07843

[R1] `notes/W2E_CORPUS_SCALE_RESULT.md`; [R2] `notes/W2E_E1_DIRECT_RESULT.md`; [R3] `notes/W2E_WIKILEX_RESULT.md`; [R4] `notes/W2E_QWEN_DISTILL_RESULT.md`; [R5] `notes/G4_0_RUN2_RESULT.md`. These local research records supply measured project results, not external peer-reviewed evidence.
