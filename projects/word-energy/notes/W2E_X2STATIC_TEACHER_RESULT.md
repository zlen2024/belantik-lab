# X2Static BERT/RoBERTa teacher screen

**Teacher improved, gate .50 belum tercapai. Tiada latihan/distillation Word2Energy baharu.** RoBERTa2Static terpilih melalui 512-anchor lexical validation; historical MRR@10 .269927 (33/60 hits), berbanding Word2Energy Wikilex V1 .200787 (22/60). Ini teacher klasik, bukan model energy-field atau chip.

## Sumber dan metodologi

[Ukur] Astra GPT-6.3 HIGH mengkaji X2Static dan pemindahan contextual language models kepada static word embeddings. Gupta & Jaggi ACL2021 https://aclanthology.org/2021.acl-long.408/ menerangkan contextual encoder BERT/RoBERTa/GPT-2 sebagai sumber training objective CBOW-style static embedding. Original pretrained paragraph vectors 12-layer daripada release pengarang https://zenodo.org/records/5055755 (record CC BY 3.0, Wikipedia dataset provenance CC BY-SA 3.0; attribution maintained). Kami menguji release BERT2Static/RoBERTa2Static, bukan raw masked-LM forward-pass benchmark. Kedua-dua release 750,000 kata ×768 dimensi; 2,336,061,773 bytes masing-masing.

[Ukur] BERT MD5 2675c81a4a5faa42483a67cd122b1b78, SHA256 69d6577550620dee5c09c84ffabcf1aabdaf1ecfbf8715b5682e987702a158b2. RoBERTa MD5 324a03b59043496951ae3b120183338f, SHA256 a246afe0a131d440214c19440f8c7a7e948a4fde6cec3582d3dfefc75d66ddc7. MD5 sepadan release. Hanya exact-match vocabulary rows dimuat daripada embedding table, normalize L2. Kandidat missing diisi dengan fixed ridge FIT-only dari centered E1-R fields kepada normalized native vectors (λ=.001; 129,878 FIT rows), supaya hybrid boleh rank keseluruhan 149,459 active words. Native vector asal tidak diubah. Native-only metric dikira juga untuk audit coverage; OOV query memberi zero. Protokol bekukan sebelum hasil SHA 5d4c4547da24d7e16bd52b5940316b95965487a876db0a35f63598121389e5a4.

[Ukur] Artifact lama torch.save format legacy persistent module IDs. Percubaan 1 metadata ZIP reader gagal; percubaan 2 weights_only reader gagal pada module ID. Repair menggunakan non-executing pickletools GLOBAL inspection dan strict class-allowlisted legacy Unpickler (inert audited WordEmbeddings stub, torch Embedding/weight/storage reconstruction sahaja) di Modal, verified published checksum sebelum load, tiada import source pengarang. Percubaan 3 berjaya menghasilkan vectors dan rankings, tetapi Modal return object TorchVersion gagal deserialize di mesin local tanpa torch. Cached JSON dan vector SHA disahkan, kemudian dikutip tanpa pengiraan semula ranking. Tiada hasil metric dilihat sebelum repair; frozen selection dan gate tidak berubah.

## Leakage dan coverage

[Ukur] Input remote screen SHA 8fd8f158873723a15c6a6a8c98b2155e14fe9c93718df2f2a845eb7b28174d, hanya vocabulary ids, boolean FIT/eval masks, 512 validation query row IDs. Gold validation dan historical kekal local; tiada label digunakan dalam OOV ridge. Historical panel hanya dibuka selepas memilih teacher berdasarkan lexical validation, teacher vector SHA dibekukan. No SemCor, holdout, PW-EVAL used by this experiment.

[Ukur] Kedua-dua release cover 143,245/149,459 active words (95.84%), 132,511/138,681 eval candidate rows, semua 512 validation queries, 978/979 positive gold endpoints, 511/512 anchors mempunyai native covered gold. 6,214 OOV filled by ridge. Full-hybrid ranking includes all eligible identities; native-only narrows candidate set. Pretraining dari raw external Wikipedia and parent LM corpora, source overlap or unobserved benchmark exposure cannot be ruled out. FIT-only ridge and no gold labels in remote screen prevent direct benchmark-label fitting. Historical panel previously viewed many times, lexical validation also reused; results exploratory rather than independent final test.

## Keputusan

[Ukur] Validation Wikilex MRR@10, 512 anchors and full eval_allowed candidates, missing filled by ridge in hybrid:

| Teacher / reference | Native MRR | Hybrid full MRR | Full hits |
|---|---:|---:|---:|
| Word2Energy V1 mean epoch6 | — | .059132 | — |
| BERT2Static | .183338 | .178122 | 182 |
| **RoBERTa2Static** | .198696 | **.197442** | 187 |

[Ukur] Paired 461 family-cluster 20k bootstrap: BERT hybrid − V1 +.118990, CI95 [.093090,.145428]; RoBERTa +.138310 [.108863,.168448]. RoBERTa chosen solely lexical validation, selection SHA c1255463a57cecb447a8d93b2a0c003a869a02fd2eb60db01fadd2563b0f6ca7. Vector SHA BERT 9ab4a61c8578ad800a7ba665580bf2b3399c798444ee0a9a4c195627cbe08070; RoBERTa 6418b7afbe376cf09e3eaca2a2934846d76b261db476784c15e99ca3a9a8254e.

[Ukur] Frozen chosen RoBERTa historical native and hybrid identical MRR .2699272487; 33/60 hits. V1 historical .200787, delta +.069140 CI95 [−.016609,+.141640] 47 clusters 20k draws. User target .50 requires ≥30 hits, and substantially better ranks; 33 hits alone not adequate. Gate requires validation paired lower95>0 and historical teacher MRR≥.50. Validation gate passed, historical target failed, distill_gate false. No student optimization or actual teacher field conversion run.

[Inferens] RoBERTa2Static is a promising source of information because there is large gain on lexical validation. Historical gains uncertain in this small panel. The tested pretrained static release does not establish raw masked-LM substitution performance. To pursue .50, a bounded next teacher candidate is target-aware contextual lexical substitution from original BERT/RoBERTa models, compare candidate coverage and calibrated contextual readout before any student training. Zhou et al. 2019 https://aclanthology.org/P19-1328/ and Arefyev et al. 2020 https://aclanthology.org/2020.coling-main.107/ show ways to condition candidate proposals on context and target. Stronger pretrained source still needs leakage disclosure.

## Lean and prospective hardware path

[Lean] `cd theory; lake env lean W2EX2StaticTeacher.lean`, exit 0; `preserve` and `unit_distance` depend on propext, Classical.choice, Quot.sound, no sorryAx. For normalized teacher u, v and linear h=.5*[u;0], Q=−||h−h'||²/8=k(cos−1), k=.5²/4. Exact spin log-BC S is bounded Q≤S≤sech²(r)Q under curvature argument. Given these bounds the Lean theorem verifies sufficient strict rank-margin condition; curvature and implementation are not proven by this theorem. Synthetic 128-word 768→900 fixture, 24 queries, exact top10 cosine vs log-BC overlap 100%, max |field| .07718, numeric bound checked. Ideal degree-zero Z1 graph span146×146, earlier stride_no_neighbor proof applies. This fixture establishes mapping feasibility only, not trained X2Static energy inference or physical-chip compatibility. No THRML run needed for teacher-only screening; if later teacher passes, check actual compiled checkpoint and simulator before hardware claims.

## Records

[Ukur] Modal apps ap-lezUbV1TZqYV7GeL5U6eBK (download), ap-fxz77fMG7K5ZIwy9kvu7rV (legacy weights-only attempt), ap-QtgQcwPoFiet5EJUY3P2h9 (restricted conversion), ap-2d9Rl3lLm2c7kqjWjoZOi8 (screen), ap-i1JsMhvasjcXVknFIjFT8v (coverage). CPU worker conversion+evaluation ~50–53s each after source download; actual billing not measured. Original files and normalized completed teacher vectors preserved in Modal volume `/x2static_teacher_v1/`. MLflow bd896773985a470abdadb8e22af4d7da. Local manifests, ranking arrays, coverage, selection and mapping fixture under `experiments/w2e/x2static_teacher_v1/`. No commit/push or HF publication. 
