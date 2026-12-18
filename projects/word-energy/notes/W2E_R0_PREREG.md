# Pradaftar R0: audit retrieval pada checkpoint beku (8 Disember 2026)

Dibekukan **sebelum** sebarang ranking sinonim dikira. Sumber: `W2E_WORD2VEC_NEXT_PLAN.md`, `PROMPT_CLAUDE_W2E_WORD2VEC_NEXT.md`. H1 asal kekal INCONCLUSIVE dan H2 asal STOP; gate R0 ialah gate dev baharu dan tidak mengubahnya. CPU tempatan, tiada latihan, tiada Modal/cloud/GPU/cip, tiada SemCor/holdout/GATE/PW-EVAL/`eval_*`. Tiada commit/push.

## 1. Checkpoint
B, B_signed, J0K11, sgns_u6, sgns_sb11 × seed 17/29/43 pada lr terpilih dalam `lr_selection.json` / `lr_selection_ab2.json` (tidak dipilih semula). Manifest (`experiments/w2e/r0/manifest.json`): SHA-256 `params.npz` dan `done.json`, T tersimpan, lr, vocab SHA, data manifest SHA. Fail hilang → buang arm itu secara simetri.

## 2. Panel sinonim
- **Sumber:** SWORDS v1.1 **dev** (`data/swords/swords-v1.1_dev.json.gz`, SHA `bc357078…`, CC-BY-3.0-US, dicatat dalam `COINCO_SOURCE_OVERLAP_AUDIT_RESULTS.md`; pautan asal https://github.com/p-lambda/swords). Ia inventori penggantian leksikal kontekstual (calon Roget/WordNet/penganotasi dengan label manusia), bukan thesaurus type-level. **Kekangan:** bukan sepenuhnya bebas (sumber dev telah diperiksa dalam analisis terdahulu; konteks berkongsi proksi sumber dengan CoInCo) dan tidak berkaitan WikiText.
- **Gold type-level:** anchor = `coinco_lemma` huruf kecil bagi target; gold = substitusi yang label majoriti-TRUE (≥50% penanda, UNSURE dikira bukan TRUE) dalam **sekurang-kurangnya satu** konteks bagi anchor itu; self dikeluarkan; substitusi berbilang perkataan dikira gold asal tetapi tidak in-vocab. Polisemi: gabungan (union) merentas konteks; anchor dengan ≥2 konteks ditandakan `polysemous`, tiada pemisahan sense. Kelas kata direkod, tidak ditapis.
- **Kelayakan anchor:** in-vocab, ≥1 gold in-vocab, bukan demo (bank, rock, spring, music). **Liputan gold asal** = bahagian gold asal bagi anchor in-vocab yang in-vocab, dilapor sebelum penapisan.
- **60 anchor:** bahagi anchor layak kepada tiga tertil kekerapan token train (`word_count`), 20 setiap tertil, dipilih mengikut `sha256("w2e-r0-2026|"+anchor)` menaik.
- **Ranking:** calon = 2,000 vocab dengan self dikeluarkan, tie dipecahkan oleh indeks vocab menaik (sama semua arm). Miss = 0.

## 3. Readout
Ising (B, B_signed, J0K11): **Hellinger** (menaik H = menurun `⟨√q_a,√q_v⟩`, ekuivalen cosine pada unit √q) dan raw G. SGNS-u6 dan sb11: cosine pada jadual input U; raw G sekunder. Tambahan deskriptif: PPMI-cosine (daripada 100k pasangan train sama) dan frekuensi (unigram).

## 4. Endpoint dan gate sinonim
MRR@10 (sasaran primer); Hit@10, Recall@10 mutlak; per seed; CI bootstrap berpasangan pada anchor, dikelompokkan (komponen bersambung: gold bertindih atau anchor ∈ gold lain), 10,000 draw kunci 20261208, satu sisi 95%, purata seed dahulu. **GO** jika ≥60 anchor layak, liputan gold asal ≥80%, L95(MRR B-Hellinger − MRR B-raw) ≥ +.03 dan L95(MRR B-Hellinger − MRR sgns_u6-cosine) ≥ −.03. Liputan gagal atau selang merentasi margin → INCONCLUSIVE. Jika parity lawan SGNS lulus tetapi kelebihan lawan raw tidak, dilapor kedua-duanya tanpa tuntutan Hellinger membaiki raw.

## 5. Neighbor prediction (berasingan daripada sinonim)
Dev sedia ada (771,760 pasangan, 150 dokumen). Ranking: raw G, calibrated `log f_pair + G/T` (T tersimpan, tiada refit), unigram, kiraan bersmoothing `p=(c(w,v)+αf)/(c(w)+α)` α=800 (nilai deskriptif daripada critic, dipilih pada dev). Candidate = 2,000 vocab tanpa pengecualian self (sepadan CE); tie ikut indeks. CE dan MRR@10 macro-dokumen; liputan query = 100% (dev in-vocab sahaja). Had: dev yang sama digunakan untuk pemilihan lr dan T.

## 6. Cabang
GO → CLI `similar`. Kegagalan jelas dalam kedua-dua similarity (CI sepenuhnya di bawah margin) dan neighbor prediction → pradaftar R1 (100k lawan 800k berarah). INCONCLUSIVE → lengkapkan diagnostik dan laporan; tiada R1 automatik, tiada rerun untuk mengejar skor.
