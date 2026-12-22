# Word2Energy: Ising Energy Landscapes as Word Representations under Sparse-Coupling Constraints in Probabilistic Hardware, Using THRML

**Master's research proposal — working draft, Chapters 1–3**

**Researcher:** Daniel Nel  
**Institution, programme, supervisor and submission date:** To be confirmed  
**Status:** Conceptual proposal for discussion. Detailed experiments, final datasets, budgets and institutional formatting remain to be developed.

## Abstract

Probabilistic computing hardware implements stochastic systems on physical substrates whose connectivity and programmable interactions may be constrained. For language-related models, this raises a question about how word representations and their operations can be expressed within a sparse interaction graph while retaining useful semantic information. This proposal investigates Word2Energy, a family of word representations based on Ising energy landscapes, as a starting point for studying that question. A word is associated with parameters defining a probability distribution over binary spin states, and relationships between words can be studied through a score derived from their distributions.

The proposed research examines semantic representation, graph structure and hardware-oriented execution together. It will compare Word2Energy with established word-representation baselines, study how interaction constraints influence model design, and evaluate agreement between mathematical references and sampling implemented in THRML. Earlier work on the IB2 contextual selector may inform a later extension to context-sensitive representations. Comparisons will distinguish learning from ordinary text from information obtained through lexical supervision or pretrained teachers. The investigation will identify operations that may remain on a conventional host, including parameter preparation and vocabulary-level retrieval.

The expected contribution is a framework and evidence for assessing the representational behavior and implementation requirements of sparse-coupling word models. Preliminary project observations motivate the investigation but do not establish a general semantic advantage or demonstrate physical hardware execution. Specific experiments and evaluation protocols will be developed subsequently.

**Keywords:** Word2Energy; Ising energy landscapes; word representations; sparse coupling; probabilistic computing; THRML; semantic retrieval.

# Chapter 1 — Introduction

## 1.1 Background of the Study

Language-processing systems rely on representations that encode relationships among words. In distributional approaches, a word is described using patterns in the contexts in which it appears. Word2Vec, particularly skip-gram with negative sampling, demonstrates how word vectors can be learned by distinguishing observed word-context pairs from sampled alternatives. These representations support similarity comparisons and other language tasks. [Mikolov et al., 2013](https://arxiv.org/abs/1310.4546)

![Published skip-gram representation](figures/pardos2020_fig1.png)

**Figure:** Skip-gram representation. Reproduced without changes from Pardos and Nam (2020), Figure 1, copyright the authors, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). https://doi.org/10.1371/journal.pone.0233207

Other methods derive static representations from global co-occurrence information, while contextual language models produce representations influenced by surrounding text. Contextual models can also be used to construct static embeddings. The representation, its training information, and the downstream comparison procedure all influence behavior. [Pennington et al., 2014](https://aclanthology.org/D14-1162/), [Devlin et al., 2019](https://aclanthology.org/N19-1423/), [Gupta and Jaggi, 2021](https://aclanthology.org/2021.acl-long.408/)

Probabilistic computing research investigates systems whose internal states are stochastic. A common mathematical model is the Ising model, whose binary variables, or spins, are influenced by local fields and interactions with other spins. An energy function assigns a value to a configuration. A probability distribution can be defined from that energy, making the system suitable for studying sampling and probabilistic inference. The energy is a mathematical model quantity unless a specific physical realization and its units have been established. [Song and Kingma, 2021](https://arxiv.org/abs/2101.03288)

A physical probabilistic system may constrain interactions between spins. Its topology can specify which units are physically connected, and its implementation may impose further limits on programmable values, updates and readout. Extropic describes Z1 as a fixed sparse graph in which a p-bit can have up to 16 neighboring couplings. This makes mapping a desired computation onto the available graph an explicit design question. [Extropic, Z1T hardware description](https://extropic.ai/writing/z1t/)

Word2Energy is positioned at the intersection of these fields. It investigates a representation in which word-specific parameters define an Ising energy landscape and an associated distribution over spin states. The initial language task is word-level semantic comparison. The longer-term question concerns language-related operations on a probabilistic substrate with constrained connectivity.

![Original schematic comparing word-vector and spin-distribution representations, informed by Mikolov et al. (2013) and Vilnis and McCallum (2015).](figures/background_word_representations.png)

## 1.2 Research Context

![ Conceptual distinction between a model interaction graph and the physical connections supplied by a backend. The graphs are illustrative and are not the Z1 layout. ](figures/sparse_mapping.png)

The intended context is a master's-level computational investigation of word representations, stochastic models and sparse probabilistic hardware. The study focuses initially on English word-level relationships. This permits the representation, its readout and its graph to be analyzed before considering larger language systems.

Z1 provides a motivating hardware context with restricted connectivity. Other probabilistic systems can have different topologies and interfaces. Yang and colleagues report a 250-magnetic-tunnel-junction probabilistic Ising machine integrated with an FPGA. That work illustrates why compatibility should be assessed against the capabilities of a particular backend. [Yang et al., 2026](https://www.nature.com/articles/s41467-026-72020-8)

![Published probabilistic Ising machine](figures/yang2026_fig1.png)

**Figure:** Probabilistic Ising machine reported by Yang et al. (2026), Figure 1, reproduced without changes, copyright the authors, [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/). This is the authors’ MTJ system, not Z1 or a Word2Energy result. https://doi.org/10.1038/s41467-026-72020-8

THRML is proposed as a software environment for studying stochastic spin models and comparing simulated sampling with mathematical reference calculations. A THRML result describes the tested simulation. A physical-device claim requires an actual hardware experiment and recorded backend configuration. [THRML repository](https://github.com/Extropic-AI/thrml)

## 1.3 Problem Statement

A word-representation method intended for probabilistic hardware must address two connected requirements. It must express useful relationships between words for a language task. Its construction, comparison and retrieval operations must also be compatible with, or deliberately partitioned across, the available physical and conventional computing resources.

A model can have a valid energy equation while its required graph does not fit a chosen substrate directly. A graph can satisfy a local degree limit while the complete task still requires operations that have not been mapped, such as storing parameters, configuring a machine, estimating a comparison score or searching a vocabulary. Degree must therefore be assessed as part of a complete computational pathway.

High-dimensional vectors are not inherently impossible on sparse hardware. Representation dimension describes how many values are used; graph degree describes the direct interactions of each physical unit. Feasibility depends on how the computation is expressed, scheduled and mapped. A high-dimensional operation may be decomposed, approximated or shared with a conventional host, but the implications of a particular mapping need to be assessed under explicit assumptions.

The project has explored Word2Energy and a separate Ising selector called IB2. These efforts supply models and reference implementations for framing the question. Current Word2Energy v3 uses independent spin fields, producing degree zero among occupied spins in the studied ideal layout. A small THRML comparison has been performed. These observations permit analysis using an analytic reference and simulation; complete vocabulary-level execution on a physical probabilistic device remains to be demonstrated. [Word2Energy v3 research record](../notes/W2E_QWEN_DISTILL_RESULT.md)

Existing semantic results require careful interpretation. A small development panel has been consulted repeatedly, and model versions differ in data, initialization, teacher information and structure. A difference between two scores cannot alone establish whether the cause is the energy representation, spin count, training information or another choice. The proposed study addresses this uncertainty through defined comparisons and by distinguishing exploratory observations from future evaluation.

The central problem is therefore: **How can word representations and their comparison procedures be formulated for a sparse probabilistic interaction graph, and how do their semantic behavior and implementation requirements compare under clearly specified conditions?**

## 1.4 Research Aim

To develop and evaluate Word2Energy as a framework for investigating word representations under sparse-coupling constraints in probabilistic computing, using mathematical references and THRML simulation.

## 1.5 Research Questions

**RQ1 — Representation.** How can word meaning and relationships between words be expressed using an Ising energy landscape and a corresponding readout?

**RQ2 — Sparse-coupling design.** How do constraints on the available interaction graph influence the formulation and mapping of a Word2Energy representation and its operations?

**RQ3 — Semantic behavior.** How does Word2Energy behave on selected word-level semantic tasks compared with relevant conventional representations under clearly described conditions?

**RQ4 — Simulation and extension.** How can a Word2Energy formulation be examined in THRML against a mathematical reference, and what would be required to extend it toward context-sensitive representations?

These questions distinguish representation, graph, semantic behavior and simulation. A poor or partially mapped design can still provide informative evidence within the stated scope.

## 1.6 Research Objectives

**RO1.** Formulate Word2Energy in terms of spin states, energy functions, word-specific parameters and a defined word-comparison operation.

**RO2.** Analyze how the representation and its operations can be expressed under a selected sparse graph and identify additional mapping requirements.

**RO3.** Compare the semantic behavior of Word2Energy with appropriate conventional representations and controls, identifying differences in training data and supervision.

**RO4.** Develop a mathematical reference and examine the corresponding stochastic formulation in THRML, then identify requirements for a possible context-aware extension.

Each objective corresponds to the research question with the same number. Detailed candidate models and evaluation procedures will be developed later.

## 1.7 Significance of the Study

The theoretical significance is to clarify how a word can be represented by an energy function and how relationships between distributions can be interpreted. The work distinguishes the number of variables in a representation from the number of physical couplings per variable.

The methodological significance lies in connecting semantic evaluation with an explicit graph and execution boundary. Language-task scores alone do not explain how a model would be placed or sampled on constrained hardware. Graph compatibility alone does not establish useful word relationships. The framework considers both questions and the evidence needed for each.

For probabilistic-hardware research, the project may provide a concrete language-oriented case study of bias programming, coupling, sampling and readout requirements. For language-representation research, it may provide evidence about spin-based representations relative to conventional baselines. A clear limitation or negative result would also inform future design.

## 1.8 Scope and Delimitations

The primary object is Word2Energy as a word-level representation. The initial task is semantic comparison or retrieval involving English words. The precise benchmark and final evaluation criteria remain to be selected after literature and data-access review.

The study considers sparse interaction graphs and THRML simulation, with Z1 as a motivating example. A physical-device experiment is not assumed as a prerequisite. If access becomes available, feasibility and configuration require separate specification.

IB2 is preliminary work on a sense selector that may inform a contextual extension. The proposal does not claim that IB2 and Word2Energy v3 are already successfully integrated. Static similarity results do not by themselves establish full language understanding, sequence-model performance, energy savings or physical-chip compatibility.

## 1.9 Operational Definitions

| Term | Meaning in this proposal |
|---|---|
| Word representation | A mathematical object associated with a word and used for comparison. |
| Spin / p-bit | A binary model variable / a physical or simulated probabilistic unit. |
| Energy landscape | Energy values assigned to possible configurations of model variables. |
| Field or bias | A parameter affecting an individual spin's state preference. |
| Coupling | A parameter describing an interaction between two spins. |
| Graph degree | The number of neighbors directly connected to a given spin. |
| Sparse coupling | An interaction structure using relatively few connections; the relevant limit depends on the selected backend. |
| Readout | The method turning a representation or its samples into a score or result. |
| THRML | A software framework used here to simulate specified stochastic spin-model operations. |
| IB2 | Earlier project work on an Ising-based contextual sense selector. |

## 1.10 Organization of the Proposal

Chapter 1 establishes background, problem, aim, questions and scope. Chapter 2 reviews relevant research on word representations, energy models, sparse probabilistic systems and contextual meaning. Chapter 3 describes the research design conceptually. Detailed experiments will be specified after the direction and practical constraints are reviewed.

# Chapter 2 — Literature Review

## 2.1 Introduction and Approach to the Review

This chapter considers distributional and contextual word representations, representations as probability distributions, Ising energy-based models, and sparse probabilistic computing. It compares what these bodies of work establish and identifies the question remaining for Word2Energy.

The existing project bibliography and literature matrix were used as starting points. A focused primary-source search was also undertaken for this draft. This is a scoping review, not an exhaustive systematic review. The proposal identifies a working uncertainty within its chosen task and hardware context, rather than asserting that no related work exists.

## 2.2 Distributional Word Representations

Word2Vec learns distributed representations from word-context observations. Skip-gram with negative sampling distinguishes observed associations from sampled alternatives. It supplies an established reference for asking whether an alternative representation preserves useful word relationships. [Mikolov et al., 2013](https://arxiv.org/abs/1310.4546)

Behavior is not determined by an algorithm's name alone. Corpus composition, context selection, negative sampling, dimensionality, vocabulary handling and training exposure all matter. Levy and Goldberg analyze SGNS as an implicit factorization of a shifted word-context association matrix, while GloVe explicitly uses global co-occurrence information. Both connect representations to distributional statistics through different formulations. Word2Energy should consequently be evaluated against meaningful baselines with documented learning signals. [Levy and Goldberg, 2014](https://papers.nips.cc/paper_files/paper/2014/hash/b78666971ceae55a8e87efb7cbfd9ad4-Abstract.html), [Pennington et al., 2014](https://aclanthology.org/D14-1162/)

A static embedding associates a reusable representation with a word type. It supports lookup and comparison, but does not independently specify which sense applies in a sentence. A static Word2Energy representation shares this task-level limitation even if its mathematical object is a distribution.

## 2.3 Contextual and Multi-Sense Representations

Contextual models such as BERT derive representations while conditioning on surrounding text. Multi-prototype methods provide another approach by allowing a word to have multiple representations associated with different usages. These methods address context and sense differently and provide reference points for a possible Word2Energy extension. [Devlin et al., 2019](https://aclanthology.org/N19-1423/), [Neelakantan et al., 2014](https://aclanthology.org/D14-1113/)

Multiple possible states in an energy model do not alone establish multiple semantic senses. Demonstration requires a mechanism connecting context with model state and a suitable sense-sensitive evaluation. Earlier IB2 work is relevant to that design question, but its results cannot automatically be assigned to the current Word2Energy representation.

Contextual models can also supply information for learning static representations. Gupta and Jaggi investigate constructing static embeddings from contextual models. This motivates comparison between teacher-derived Word2Energy and static vector controls receiving comparable information. Models trained solely from a local corpus and models initialized or supervised by an external teacher have different learning histories. [Gupta and Jaggi, 2021](https://aclanthology.org/2021.acl-long.408/)

## 2.4 Words as Distributions

A word can be associated with a probability distribution. Gaussian word embeddings have been investigated as a way to express properties of representations and relationships through densities. This provides a conceptual precedent, although Gaussian models and Ising systems use different state spaces and computational mechanisms. [Vilnis and McCallum, 2015](https://arxiv.org/abs/1412.6623)

Distributional representations raise a readout question: should two distributions be compared by overlap, distance or another property? The selected rule determines what can be expressed and needs evaluation as part of the method. A symmetric overlap score assigns the same value to a pair regardless of order and cannot alone encode every directional relationship. High overlap also does not establish interchangeability in every context.

Word2Energy consequently needs an explicit definition of both the distribution associated with a word and the comparison between distributions. This makes the energy-landscape idea a mathematical object rather than only an analogy.

## 2.5 Energy-Based Models and Ising Systems

An energy-based model associates an energy with a state or configuration. Under a Boltzmann distribution, lower-energy configurations receive higher relative probability at a specified temperature. The energy defines a compatibility structure, while training and inference determine how parameters are learned and used. Different objectives and sampling methods lead to different methodological considerations. [Song and Kingma, 2021](https://arxiv.org/abs/2101.03288)

An Ising formulation uses binary spin variables with unary and pairwise terms. Conceptually,

\[
E_w(\mathbf{s})=-\sum_i h_{w,i}s_i-\sum_{(i,j)\in\mathcal{E}}J_{w,ij}s_i s_j,
\qquad s_i\in\{-1,+1\}.
\]

Here \(h_{w,i}\) is a word-specific field and \(J_{w,ij}\) is an interaction permitted by edge set \(\mathcal{E}\). The graph and parameterization determine the relationships the model can express. A model without pairwise interactions remains an Ising distribution, with more restricted structure than a coupled system.

![Illustrative Ising notation](figures/ising_notation.png)

**Figure:** Illustration of spin states, local fields and couplings; this graph is conceptual, not a claim about the trained model.

The existence of many possible spin configurations does not prove that a model has learned distinct semantic valleys. Such a claim requires an interpretation connecting model states to senses and task-specific evidence.

## 2.6 Sparse Graphs and Probabilistic Hardware

Sparse graphs limit direct interactions, while enabling designs that use their structure. Aadit and colleagues investigate a sparse Ising-machine architecture and the role of sparsification and parallelism. This study establishes graph structure as a design concern. Its performance findings are specific to its systems and benchmark settings and cannot automatically be transferred to Word2Energy. [Aadit et al., preprint](https://arxiv.org/abs/2110.02481)

Z1 provides a concrete fixed-connectivity context. Its hardware description identifies a sparse graph with programmable interactions on available connections. The limit concerns each p-bit's neighboring couplings. It does not imply that the entire model is limited to 16 p-bits or that all high-dimensional representations require all-to-all coupling. [Extropic, Z1T hardware description](https://extropic.ai/writing/z1t/)

When a desired model graph differs from a hardware graph, mappings or transformations may be investigated. Minor embedding has been studied in quantum annealing and helps frame the difference between logical and physical graphs. Its assumptions and guarantees cannot simply be transferred to probabilistic sampling hardware. A mapping may need additional variables, repeated execution or host computation, depending on the approach. [Choi, 2008](https://arxiv.org/abs/0804.4884)

Satisfying a degree limit is one property of a proposed mapping, but it does not establish a complete implementation. Graph topology, parameter programming, placement, sampling, readout and data movement all contribute to the pathway.

![Published probabilistic Ising machine measurements](figures/yang2026_fig2.png)

**Figure:** Experimental characterization from Yang et al. (2026), Figure 2, reproduced without changes, copyright the authors, [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/). The results are from the published MTJ system, not Word2Energy. https://doi.org/10.1038/s41467-026-72020-8

## 2.7 Simulation and Verification with THRML

Simulation permits examination of a stochastic model before a physical backend is available. A mathematical or exact reference provides a basis for checking simulated quantities. Agreement in one case supports the tested case and settings; additional graphs, parameters and complete workloads require their own assessment.

The Thermalizers work describes a framework for translating stochastic programs into hardware-aware energy models, using Torx and THRML in its software pathway. This is relevant to the wider ecosystem. The present proposal uses THRML as a research and validation environment; a particular compiler or backend capability must be verified separately. [Amico et al., 2026](https://arxiv.org/abs/2608.01615)

## 2.8 Semantic Evaluation and Interpretation

A benchmark measures the construct defined by its data and procedure. Similarity, topical association and contextual substitutability are related but distinct. SimLex-999 was designed to assess semantic similarity, illustrating why task choice matters when interpreting whether word representations are close. [Hill, Reichart and Korhonen, 2015](https://aclanthology.org/J15-4004/)

Lexical substitution concerns whether candidate words can replace a target in a context. Wada and colleagues investigate contextual augmentation and language models for lexical simplification. This differs from static context-free retrieval, so results should be described in their actual task setting. [Wada, Baldwin and Lau, 2023](https://aclanthology.org/2023.findings-emnlp.627/)

Semantic evaluation must specify the relationship measured, candidate selection, available training information and protection of unseen data. Project panels used repeatedly during development remain useful historical evidence, but stronger generalization claims need a later evaluation design that addresses their prior use.

![Illustrative ranking evaluation](figures/ranking_example.png)

**Figure:** Hypothetical example of ranking evaluation; the example is illustrative and does not report experimental performance.

## 2.9 Synthesis and Working Research Gap

The literature establishes relevant foundations. Word2Vec and related methods provide distributional representations. Contextual and multi-prototype methods investigate variation in meaning. Distributional embeddings model words as probability distributions. Ising and probabilistic-hardware studies provide a framework for stochastic states under graph constraints.

These foundations leave a scoped question for this proposal: how do a Word2Energy representation, its semantic readout and its required operations behave together when considered against an explicitly selected sparse probabilistic graph? The uncertainty concerns both semantic behavior and the boundary between spin-model operations and host-side computation.

This is not a claim of worldwide novelty. Continuing review of probabilistic language models, binary representations and hardware mapping is needed before stronger novelty claims. Existing project outcomes need controlled comparisons before an effect can be attributed specifically to the Ising formulation.

## 2.10 Conceptual Framework

![ Conceptual Word2Energy pathway from word-specific fields to Ising distributions, overlap score and candidate retrieval. Current v3 uses independent spins. ](figures/word2energy_representation.png)

**Language information → Word2Energy parameters → Ising energy and spin distribution → word-comparison readout → semantic evaluation.**

The graph and hardware context constrain how the energy model and readout may be represented or executed. Mathematical calculations and THRML provide ways to examine parts of that pathway. Conventional baselines and controls help interpret semantic results. An optional contextual selector could add context-dependent influence, subject to a separately defined design.

Each arrow represents a question to be specified and assessed. The framework does not imply that the complete pathway already executes on physical hardware.

# Chapter 3 — Research Methodology

## 3.1 Introduction

This chapter sets out the proposed approach for answering the research questions. It explains the study design, conceptual model, role of comparisons, and principles for data, simulation and evaluation. Specific experimental configurations and final protocols will be developed later.

## 3.2 Research Design and Rationale

The study will use a quantitative computational research design combining model formulation, comparison and verification. This suits questions about a mathematical representation, its behavior on language tasks, and the relationship between its logical graph and a constrained substrate.

The work will proceed iteratively. A formulation will first be specified clearly enough to derive or calculate reference behavior. Its semantic use and graph requirements can then be investigated. THRML will be used to examine selected stochastic operations against reference calculations. Findings may lead to revisions; these should be documented rather than presented as fixed from the outset.

## 3.3 Research Object and Proposed Model

The central research object is a Word2Energy representation associated with a word. Conceptually, it consists of spin variables and parameters defining an Ising energy function. A mathematical rule maps those parameters to a distribution over states. A comparison rule then produces a score for two word representations.

The current independent-spin formulation is one starting point. Some quantities in its distribution and comparison score can be calculated analytically, supporting verification and an initial sparse representation analysis. Other interaction structures may be considered later if their graph, energy and interpretation are specified before evaluation.

The proposal does not assume that adding spins improves meaning, or that adding couplings automatically creates useful senses. Those are design and empirical questions requiring appropriate comparisons.

## 3.4 Conceptual Variables and Observations

The study considers three connected groups of concepts:

1. **Representation and learning:** structure and capacity, learning information, and the word-comparison rule.
2. **Graph and execution:** model variables, allowed interactions, degree, placement, and division of operations between backend and host.
3. **Observed behavior:** semantic outcomes, agreement between reference and simulator, and resources or assumptions required by a specified pathway.

Comparisons need to identify what changes. Models differing simultaneously in size and training information can be described, but their difference cannot isolate the effect of sparsity.

## 3.5 Data and Information Sources

The initial application concerns English text and word-level semantic resources. Existing project work has used WikiText-103 and lexical resources as starting points. Selection will consider task fit, access, licensing, vocabulary coverage, and meaningful separation between development and final evaluation. [Merity et al., 2017](https://arxiv.org/abs/1609.07843)

Information supplied by a pretrained teacher will be documented separately from information learned from the selected corpus. Where teacher pretraining cannot be fully audited, that limitation will be stated. Previously consulted project panels will be treated as development evidence. A later evaluation design should identify what information is held back and how it is protected before model choices are made.

The detailed dataset list, preparation, sample size and resource budget remain to be developed. This proposal does not declare an unexamined dataset independent or licensed for every intended use.

## 3.6 Comparisons and Controls

Word2Vec/SGNS is a natural conventional reference because the project studies word representations and has previously investigated skip-gram learning. Additional static or teacher-derived representations may be relevant, depending on the final question.

Comparisons must account for the information each model receives. A model trained from corpus co-occurrences and one initialized from a pretrained contextual teacher do not have equivalent learning histories. To investigate a representation's effect, an appropriate control should receive comparable training information and be evaluated under defined candidate and data conditions.

Capacity, parameter count and compute are different comparison criteria. Matching choices will be made when an experiment is designed, and remaining differences reported. Simpler scoring rules or learning signals can serve as controls when they answer a specific question.

## 3.7 Conceptual Procedure

![ Proposed relationship between model formulation, sparse-graph analysis, semantic comparison, reference calculations and THRML simulation. ](figures/research_framework.png)

The proposed work is organized into connected stages:

1. **Formulation.** Define the representation, energy, graph and comparison rule. Identify assumptions and quantities that can be calculated exactly.
2. **Semantic study.** Establish the word relationship being studied and compare Word2Energy with relevant representations under documented conditions.
3. **Sparse-graph analysis.** Describe logical interactions and the requirements for mapping the representation and associated operations to a selected graph.
4. **Simulation and verification.** Use mathematical reference calculations and THRML to examine agreement for selected operations. Record comparison limits.
5. **Contextual extension.** If supported by the preceding analysis, develop a separate design informed by IB2 and identify a task testing context-dependent behavior.

These stages describe research logic. They are not a frozen schedule or a specific training recipe. Detailed experimental decisions will be made when the relevant study is ready.

## 3.8 Measures and Analysis Principles

Semantic behavior will be evaluated using measures appropriate to the selected task. A ranking measure can describe where relevant items appear; a hit measure can indicate whether a relevant item appears within a specified range. Similarity judgments and contextual tasks may require other measures. The measure, candidate population and treatment of missing vocabulary must match the research question.

A comparison should describe the unit of analysis, sources of variation and uncertainty where supported by the data. One development score does not establish a general advantage. Differences across words, contexts or training runs should be examined rather than hidden by an aggregate.

A quantity estimated from simulation samples can be compared with a mathematical reference where one exists. Sampling uncertainty, correlations, numerical precision and failure modes affect interpretation. A matching example establishes agreement for the tested example and settings.

Graph compatibility is one hardware-oriented observation among several. The full pathway should eventually describe storage and programming, sample generation, readout and host computation. Physical latency or energy cannot be inferred solely from a sparse graph or simulator run.

## 3.9 Research Quality and Reproducibility

Maintain a clear distinction between exploratory development and later evaluation. Research records should identify model version, data source and split, code, parameters, seed where applicable, execution environment and outputs. The project uses MLflow for experiment records; requirements for each future experiment will be specified with its protocol.

Report unsuccessful or inconclusive outcomes where they affect interpretation. Lean may support suitable formalizable mathematical claims. A proof concerns its encoded statement and assumptions; it does not automatically establish implementation correctness or a hardware result.

## 3.10 Ethics, Licensing and Data Management

The initial computational study does not involve recruiting human participants. Institutional requirements should be checked before any future human evaluation, data collection or other activity requiring approval.

Corpora, lexical resources, pretrained models and checkpoints have different licences and attribution requirements. Review these for intended research and distribution. Shared artifacts should omit credentials and unrelated personal information. Storage, backup and publication remain subject to institutional and project requirements.

## 3.11 Feasibility, Risks and Alternatives

The study can begin with mathematical references, existing code and a simulator. If physical hardware is unavailable, the project can still study formulation, semantic behavior, ideal graph mapping and simulation. Physical performance remains open.

Risks include uninformative semantic data, overlap between teacher pretraining and evaluation resources, limited compute, and failure to outperform controls. Document limitations, adapt the research question or design when justified, and retain negative or inconclusive results. No particular improvement is assumed.

## 3.12 Alignment of Questions and Method

| Research question | Objective | Proposed approach | Evidence sought |
|---|---|---|---|
| RQ1 — How can words and relationships be represented? | RO1 — Formulate Word2Energy and readout | Mathematical model and reference calculations | Explicit representation, energy and interpretable comparison |
| RQ2 — How do sparse constraints affect formulation and mapping? | RO2 — Analyze graph and operation requirements | Logical and hardware-graph analysis | Graph properties, assumptions and host/backend operations |
| RQ3 — How does Word2Energy behave on semantic tasks? | RO3 — Compare with relevant baselines | Computational comparison using suitable language data | Task outcomes, comparison conditions and limitations |
| RQ4 — How can it be examined in THRML and extended toward context? | RO4 — Verify operations and identify extension requirements | Reference-to-simulator study and contextual design analysis | Agreement or discrepancies in specified cases and a justified contextual direction |

## 3.13 Chapter Summary

The methodology proposes a connected computational study of representation, sparse graph structure, semantic behavior and simulator verification. It establishes the approach and evidence needed for each question. Detailed data, settings, controls and final evaluation protocols will be developed after the direction and constraints are reviewed.

# References

Aadit, N. A., et al. “Massively Parallel Probabilistic Computing with Sparse Ising Machines.” Preprint. https://arxiv.org/abs/2110.02481

Amico, M., et al. “Thermalizing Stochastic Programs.” 2026. https://arxiv.org/abs/2608.01615

Choi, V. “Minor-Embedding in Adiabatic Quantum Computation: I. The Parameter Setting Problem.” 2008. https://arxiv.org/abs/0804.4884

Devlin, J., Chang, M.-W., Lee, K., and Toutanova, K. “BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.” NAACL, 2019. https://aclanthology.org/N19-1423/

Extropic. “Z1T: Transformer-like models for Z1.” Hardware description. https://extropic.ai/writing/z1t/

Extropic AI. THRML software repository. https://github.com/Extropic-AI/thrml

Gupta, P., and Jaggi, M. “Obtaining Better Static Word Embeddings Using Contextual Embedding Models.” ACL-IJCNLP, 2021. https://aclanthology.org/2021.acl-long.408/

Hill, F., Reichart, R., and Korhonen, A. “SimLex-999: Evaluating Semantic Models With (Genuine) Similarity Estimation.” Computational Linguistics, 2015. https://aclanthology.org/J15-4004/

Levy, O., and Goldberg, Y. “Neural Word Embedding as Implicit Matrix Factorization.” NeurIPS, 2014. https://papers.nips.cc/paper_files/paper/2014/hash/b78666971ceae55a8e87efb7cbfd9ad4-Abstract.html

Merity, S., et al. “Pointer Sentinel Mixture Models.” 2017. https://arxiv.org/abs/1609.07843

Mikolov, T., Sutskever, I., Chen, K., Corrado, G., and Dean, J. “Distributed Representations of Words and Phrases and their Compositionality.” 2013. https://arxiv.org/abs/1310.4546

Neelakantan, A., Shankar, J., Passos, A., and McCallum, A. “Efficient Non-parametric Estimation of Multiple Embeddings per Word in Vector Space.” EMNLP, 2014. https://aclanthology.org/D14-1113/

Pardos, Z. A., and Nam, A. J. H. “A university map of course knowledge.” PLOS ONE 15(5), e0233207, 2020. https://doi.org/10.1371/journal.pone.0233207

Pennington, J., Socher, R., and Manning, C. “GloVe: Global Vectors for Word Representation.” EMNLP, 2014. https://aclanthology.org/D14-1162/

Song, Y., and Kingma, D. P. “How to Train Your Energy-Based Models.” 2021. https://arxiv.org/abs/2101.03288

Vilnis, L., and McCallum, A. “Word Representations via Gaussian Embedding.” ICLR, 2015. https://arxiv.org/abs/1412.6623

Wada, T., Baldwin, T., and Lau, J. H. “Unsupervised Lexical Simplification with Context Augmentation.” Findings of EMNLP, 2023. https://aclanthology.org/2023.findings-emnlp.627/

Yang, S., et al. “250 magnetic tunnel junctions-based probabilistic Ising machine.” Nature Communications 17, 5368, 2026. https://doi.org/10.1038/s41467-026-72020-8

## Literature search record

A targeted scoping search was performed on 22 December 2026 using the web literature and search service. Existing project references and literature notes were also consulted. Searches combined the concepts below. Sources retained in this draft address at least one of the research questions.

| Search concepts | Sources retained and reason |
|---|---|
| Word2Vec, negative sampling, word-context matrix, GloVe | Mikolov et al.; Levy and Goldberg; Pennington et al. for distributional baselines |
| Gaussian word embedding, contextual representation, multi-prototype | Vilnis and McCallum; Devlin et al.; Neelakantan et al. for alternative representation mechanisms |
| Contextual-to-static embeddings, lexical substitution, semantic evaluation | Gupta and Jaggi; Wada et al.; Hill et al. for teacher and task interpretation |
| Sparse Ising machines, graph embedding, thermodynamic programs, Z1 | Aadit et al.; Choi; Amico et al.; Extropic for connectivity and mapping |
| 250 MTJ probabilistic Ising | Yang et al. for a distinct physical platform |

Primary sources, original papers, author releases and official hardware descriptions were preferred. Sources solely about unrelated applications were outside this targeted synthesis. Search coverage is not exhaustive, no date restriction was applied, and detailed forward citation tracing and full-text critical reading remain ongoing. The results establish a scoped working question, not an exhaustive novelty claim.
