# Lexical substitution teacher — Qwen2.5-7B AWQ

**Teacher historical MRR@10 .423909, 40/60 hit, best teacher to date. User .50 gate failed; no Word2Energy distillation launched.** This is a zero-shot, instruction-driven lexical substitution teacher with full vocabulary static retrieval tail. Current exported Word2Energy V1 remains .200787.

## Approach and provenance

[Inferens, Astra GPT-6.3 HIGH] Wada et al. 2023 https://aclanthology.org/2023.findings-emnlp.627/ shows context augmentation and an ensemble with InstructGPT can support lexical substitution. Zhou et al. 2019 https://aclanthology.org/P19-1328/ and Arefyev et al. 2020 https://aclanthology.org/2020.coling-main.107/ motivate target-aware scoring. LexSubCon uses WordNet, so excluded as direct teacher for this WordNet-derived historical benchmark. ParaLS and ProLex rely on additional lexical or benchmark-linked supervision; zero-shot prompt avoids using their labels directly. Use pretrained instruction LM specialized via prompt for ranked one-word synonyms, compare target alone and target with eight corpus-context examples, both without target benchmark examples or candidate gold.

[Ukur] Qwen/Qwen2.5-7B-Instruct-AWQ, official Apache-2.0 checkpoint https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-AWQ revision b25037543e9394b818fdfca67ab2a00ecc7dd641, safetensors, trust_remote_code=False, vLLM .8.5, torch 2.6, AWQ FP16 inference on L4. No model training or manual tuning. Frozen protocol `W2E_LEXSUB_TEACHER_PROTOCOL.md`, SHA eb8fa6e5994cb843f4e90591f89fa357f912854e05b4e50e00019483a69230a5. Greedy temperature0, max96, seed17, prompt request up to12 one-word synonyms. Strict JSON extraction, exact lowercase singleton vocab mapping, self/duplicate/ineligible candidates removed; malformed response contributes empty pure list. No external API sending prompts, all inference on Modal.

[Ukur] Full candidate vocabulary static tail from frozen RoBERTa12 hybrid cosine vector SHA 6418b7afbe376cf09e3eaca2a2934846d76b261db476784c15e99ca3a9a8254e. Bare/context hybrid rank genuine teacher candidates first, then static fallback. RRF fusion on union generated rows and top64 static candidates scores 1/(2+r_bare)+1/(2+r_context)+.5/(2+r_static64), absent term zero, tie compact row. Remaining tail follows baseline. No candidate list shown in prompt. Fused order can rank novel candidates outside baseline top64. Validation candidates full eval_allowed, historical all active 149,459 words. User target historical full MRR≥.50 and validation lower95>0 vs V1.

## Leakage and evaluation

[Ukur] Input SHA 1e20c4107972bedf3fb7ef6ed89a50775cb633ed733ed103806df6e297aeab04, only ids, family & FIT/eval masks, query row IDs. Existing FIT-only cached masked neighbors SHA 1c323a067c4c9c2c73c89dd9a6317a0e73c46dd470e7db9336f00b8c10e93c86; each nonempty context verifies all neighbor rows FIT allowed and different target family. Gold labels local only, teacher sees target word and unlabeled corpus windows, no gold, no evaluation demonstrations, no WordNet query. All 512 lexical validation anchors evaluated first. Chosen readout frozen by validation before historical query batch. No SemCor, holdout, or PW-EVAL. Direct evaluation-label leakage controlled; external LLM pretraining/instruction tuning lexical-resource and benchmark exposure unknown, and both panels are reused development. Result is exploratory and cannot establish benchmark independence.

[Ukur] Validation 1,024 prompts; 47,646 generated tokens, 510/512 bare JSON valid, 512/512 contextual valid, mean 7.53 distinct nonempty contexts, mean eligible genuine candidates 6.08 bare and 5.94 context. Historical 120 prompts/5,152 generated tokens, all valid JSON, mean 8 contexts, mean eligible genuine 9.05 bare and 8.33 context. CPU fixture strict parser/filter/rank fusion passed.

## Results

[Ukur] Lexical validation 512 anchors:

| Arm | MRR@10 | Hits |
|---|---:|---:|
| Word2Energy Wikilex V1 | .059132 | — |
| X2Static RoBERTa12 hybrid | .197442 | 187 |
| Qwen bare generated only | .303675 | 228 |
| Qwen context generated only | .287514 | 219 |
| Qwen bare + static tail | .324350 | 272 |
| Qwen context + static tail | .308508 | 271 |
| **Qwen bare/context/static RRF** | **.330503** | **282** |

[Ukur] RRF vs static lexical Δ +.133061 CI95 [.095982,.171193], vs V1 +.271371 [.236458,.307454], 461 family-cluster pairs, 20k draws. Context vs static +.111066 [.073841,.148862], bare +.126907 [.089364,.165722]. Only RRF chosen prior to historical. Selection SHA 323ff5d0b3dcb1e6a751db2f033a4c78364f1578f81ba8d125a3142c3bd29cbe.

| Historical teacher/model | MRR@10 | Hits/60 |
|---|---:|---:|
| Word2Energy V1 | .200787 | 22 |
| RoBERTa12 hybrid | .269927 | 33 |
| Qwen7B RRF | **.423909** | **40** |

[Ukur] Selected RRF historical delta vs static +.153981 CI95 [.055251,.234373], 47 family clusters and 20k paired draws. 20/60 first-place hits. Remaining gap to .50 .076091. Val gate pass but historical <.50, distill_gate false. No teacher-generated FIT training corpus or student optimization, no new energy checkpoint. User asked distill only on .50.

[Inferens, Astra post-run] Largest signal came from explicitly eliciting lexical substitution from instruction model, not scaling X2Static. RRF improved bare hybrid only .006153 lexical MRR; contextual vs bare lower. This suggests target knowledge from the model is important, while contexts as currently truncated/masked may add little or shift senses. A single bounded next teacher experiment is Qwen2.5-32B-Instruct-AWQ scale with **same** prompts, windows, parser, fusion and X2Static tail. Lock RRF as sole challenger, compare 512 lexical paired family bootstrap lower95>0 vs Qwen7B RRF before historical selection; historical threshold .50 before student. A difference equivalent to five more first-place corrections could cross target, not a guarantee. This next teacher run was not started in this experiment.

## Lean and Z1 path

[Lean] `cd theory; lake env lean W2ELexSubTeacher.lean`, Lean4.36.0, exit0. `symmetric_error`: (z−x)^2+(z−y)^2=2(z−(x+y)/2)^2+(x−y)^2/2 for directional teacher scores x,y and symmetric student z; `symmetric_no_cycle`: strict three-way directional preference cycle is impossible under symmetric score; `sparse_boost_tail`: nonnegative boost preserves dominance over a lower unboosted tail. All standard propext, Classical.choice, Quot.sound, no sorryAx. Astra independently checked same statements in memory. These check arithmetic and representability limits, not teacher ranking accuracy, optimized approximation, or actual hardware. Student if gate passed would use FIT-only teacher ranked distributions and exact log-BC rowwise contrastive distillation, 900 unary independent fields, ideal Z1 stride-five degree0 graph (previous Lean/layout fixtures). Directional teacher and symmetric student differ, so even high teacher score does not guarantee student target. No actual compile/THRML/hardware measured for Qwen teacher.

## Records

[Ukur] Modal L4 app ap-zneCAyX0i28qclWIhA8qpL, validation 220.26s including download; historical 38.14s, cached model; image build separate; actual billing not measured. Model cache preserved in Modal volume wordenergy-lexsub-modelcache, raw outputs/ranks in `/lexsub_teacher_v1/` on results volume and local `experiments/w2e/lexsub_teacher_v1/`. MLflow 0b17c89d230f4addb4fc3d2d2dcdea34. No commit/push/HF publication.
