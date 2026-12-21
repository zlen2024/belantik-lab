# Research timeline

The source of truth for the detailed chronology is [Git history](GIT_HISTORY.tsv), the original frozen protocols, the report and the run ledger.

1. **Nov 10–12** — original Word2Torx/Word Energy exploration, workspace migration, exact Ising embedding and Gaussian baseline. See the first chat threads, [Word Energy README](../../projects/word-energy/README.md) and [plans](../../projects/word-energy/plans/).
2. **Nov 23–29** — IB2 sense mechanism, failed original R3, teacher transfer and synthetic shared-topic/anchor experiments; prior warm-up recovered much of the synthetic deficit, but the text mechanism remained unresolved. Read [IB2 protocol](../../projects/word-energy/notes/SENSE_MECHANISM_GATE_PROTOCOL.md) and [results](../../projects/word-energy/notes/ISING_B_RESULTS.md).
3. **Nov–Dec** — R5 through R5g THRML sampling, parallel tempering, Z1-compatible gadget topology, cluster-flip moves and hybrid training. The chain includes unsuccessful gates and measurement corrections. See [detailed timeline](../../projects/word-energy/report/TIMELINE.md), [hardware synthesis](../../projects/word-energy/notes/SYNTHESIS_HARDWARE_R5.md), and [GPU port](../../projects/word-energy/gpu_port/README.md).
4. **Dec 6 onward** — G4-0 measurements and calibration; subsequent work branched into Word2Energy lexical embeddings following the review. See [G4-0 run 2](../../projects/word-energy/notes/G4_0_RUN2_RESULT.md). Revisit the frozen protocol and critique before any G4-1 extension.
5. **Dec 17–21** — Word2Vec/SGNS reference, joint energy readout, independent 900-spin field embedding, direct corpus training, masked-frame ranking, lexical supervision from contextual judgments and Wiktionary, and capacity/rank-aware ablations. See [model progress](MODEL_PROGRESS.md) and [experiment index](EXPERIMENT_INDEX.md).

The project explores energy-based semantic embeddings and a route to thermodynamic hardware. Classical references, THRML simulation and physical-chip measurements are distinct evidence tiers.
