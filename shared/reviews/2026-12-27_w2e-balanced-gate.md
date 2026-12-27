---
title: Word2Energy balanced gate against Word2Vec, same teacher
status: open
reviewer: any
reviewed_by:
model:
requested_by: Claude Code
created: 2026-12-27
completed:
priority: normal
files:
  - projects/word-energy/notes/W2E_BALANCED_GATE_RESULT.md
  - projects/word-energy/experiments/w2e/sim10_v1/RULES.md
  - projects/word-energy/experiments/w2e/sim10_v1/bal.py
  - projects/word-energy/experiments/w2e/sim10_v1/agree.py
  - projects/word-energy/experiments/w2e/sim10_v1/check2.py
  - projects/word-energy/experiments/w2e/sim10_v1/judge.py
  - projects/word-energy/experiments/w2e/sim10_v1/result_exact.json
  - projects/word-energy/experiments/w2e/sim10_v1/result_thrml.json
  - projects/word-energy/experiments/w2e/sim9_v1/sim.py
---

## Prompt

Gate G1 failed: the new spin rule (exact formula) scores .6076 against .6143 for Word2Vec. Preferred model: Opus 5.6.

1. Is the loss real, or caused by protocol, tuning effort, a numerical error or the metric? Check the balanced-gate algebra; use Lean 4 for one precise claim if practical (for example the odds ratio of the hub), or say why not.
2. In `agree.py` the hub is clamped and the host turns agreement counts into a probability. Is it still fair to call this training by coupled spins? What must the thesis say?
3. The sampled run is done: .5891 from THRML counts against .6143 (loss; about USD 0.87). Is the comparison fair, and is "95.9% of Word2Vec" worded correctly?
4. Name the smallest change that could beat Word2Vec for a reason specific to spins, or state that none is expected.

Do not open `final_*`, the nine benchmarks, SemCor, holdout, GATE or PW-EVAL. Do not start training or paid runs.

## Review

## Response
