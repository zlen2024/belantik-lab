# Pradaftar: skala corpus WikiText-103 (8 Disember 2026)

Dibekukan sebelum kiraan WT103. Kelulusan pengguna: muat turun WikiText-103 train dan satu Word2Vec pretrained; CPU/storan tempatan; tiada cloud berbayar, cip, commit, push, upload. Verdict lama tidak diubah (H1 INCONCLUSIVE, H2 STOP, R0 INCONCLUSIVE, coverage WT2 GAGAL).

## 1. Corpus
- `Salesforce/wikitext` `wikitext-103-raw-v1`, dua parquet **train** sahaja (CC-BY-SA-3.0 / GFDL). Hash dalam `data/wikitext103/SOURCE.json`. Tokenizer projek `[a-z]+` huruf kecil.
- **Pengecualian kebebasan:** 600 artikel train WikiText-2 (FIT 450 + dev 150 yang dipakai tuning lalu) dikeluarkan mengikut tajuk casefold. Validation/test WikiText tidak dibaca. Selebihnya ialah corpus; kebebasan daripada kerja lalu terjamin pada peringkat artikel (bukan pada peringkat kandungan sekunder, mis. petikan salinan), jadi keputusan dilapor sebagai **dev**.

## 2. Panel
Panel lama `experiments/w2e/vocabcov/panel.json` (60 anchor, 476 gold asal; sha256 direkod dalam MLflow) dipakai semula, tidak diubah. Penyebut = 476.

## 3. Coverage
- Grid vocab beku: V ∈ {5k, 10k, 20k, 30k, 50k, 75k, 100k, 150k}; vocab = V jenis paling kerap (tie: abjad) dengan kiraan ≥ 5.
- **Gate:** V terkecil dengan liputan gold asal ≥ 0.80 **dan** semua 60 anchor layak (anchor dalam vocab dan ≥ 1 gold dalam vocab). Laporan: min_count di V, per tertil, kekerapan gold (median, p10, < 20, < 50), siling (gold dengan kiraan ≥ 1, ≥ 5 dalam seluruh corpus).
- Jika tiada V lulus: diagnosis dan laporan akhir; tiada panel lain.

## 4. Kawalan pretrained (jika gate §3 lulus)
- Satu model Word2Vec pretrained dengan sumber/terma disahkan; ranking cosine pada calon sama (vocab terpilih), anchor sama. Baseline: kiraan corpus. Lapor OOV pretrained, MRR@10, Hit@10, Recall@10 mutlak, gain berpasangan lawan baseline (bootstrap kluster, kunci 20261208, 10,000), miss = 0.
- **Sensitif (beku):** L95(gain MRR@10) > 0 **dan** MRR@10 pretrained ≥ 0.10. Jika gagal: audit evaluator, tiada latihan.

## 5. Latihan (jika §4 sensitif)
Pradaftar berasingan sebelum latihan; SGNS u6 lawan Word2Energy 6-spin, exposure/seed sepadan, WordNet hanya gold penilaian, top-k/logsumexp dalam chunk, profil RSS/masa dahulu.

## 6. Tambahan beku sebelum kawalan (ditulis selepas coverage, sebelum sebarang ranking)
- Kawalan: `GoogleNews-vectors-negative300.bin` (3,644,258,522 bait; cermin HF `NathaNn1111/word2vec-google-news-negative-300-bin`; fail asal Google word2vec, kod/vektor arkib Google di bawah Apache-2.0; cermin menandakan MIT; hash direkod). Dibaca sebagai fail binari (tiada pickle).
- Carian: kata huruf kecil tepat; tiada → OOV. Calon = vocab terpilih; calon OOV diberi skor −inf (di hujung); anchor OOV = miss (0). Self dikecualikan, tie ikut indeks menaik, cosine.
- Baseline frekuensi: calon mengikut kiraan corpus menurun (sama untuk semua anchor).

## 7. Latihan (dibekukan selepas kawalan sensitif, sebelum sebarang latihan atau ranking model)
- **Kawalan:** MRR@10 pretrained 0.2356, gain lawan frekuensi +0.234 (L95 +0.170); kriteria §4 lulus. Calon OOV pretrained 52.7% (anchor 1/60, gold dalam vocab 1.2%).
- **Data:** WT103 token ids V = 150k (`experiments/w2e/corpus103/tokens.npz`), dev = artikel dengan `sha256("w2e-103-dev|"+tajuk) % 100 == 0` (311 artikel), train = selebihnya. Tetingkap ±2, span penuh dalam vocab. 5,000,000 pasangan tak berarah (seed 17), disimetrikan → 10,000,000 berarah, dikocok sekali (kunci 20261208), 10 epoch × 1,000,000 pasangan segar (fresh) = 19,530 langkah, batch 512, R = 5, Adam klip 5. Noise = unigram^.75 train; `f_pair` tambah-0.5 daripada 10M pasangan.
- **Lengan:** `B` (Ising 6-spin, λ ≥ 0), `sgns_u6` (untied d = 6; kawalan utama), `sgns_sb11` (signed-bilinear 11 parameter; kawalan padanan parameter). Seed 17, 29, 43. LR diwarisi daripada pemilihan WT2 (B .03, u6 .01, sb11 .003); **tiada penalaan LR pada skala ini** (had).
- **Readout sinonim (60 anchor, vocab penuh 150k, self dikecualikan, tie ikut indeks):** B = Hellinger pada sqrt q (utama) dan raw G; SGNS = cosine pada jadual input U (utama) dan raw G. Metrik MRR@10, Hit@10, Recall@10; miss = 0; purata merentas seed per anchor; bootstrap kluster (kunci 20261208, 10,000).
- **Kriteria (beku):** (i) lengan "di atas lantai" jika L95(MRR@10 − baseline frekuensi) > 0; (ii) "dekat Word2Vec" ditakrifkan sebagai MRR@10 ≥ 50% daripada pretrained (0.118); (iii) B − sgns_u6 (utama) dilapor dengan L95; margin parity −0.03 seperti R0. Ini keputusan dev; tidak mengubah verdict lama.
- **CE jiran (sekunder):** 6,000 pasangan dev rawak (seed 20261208; dikecilkan daripada 30,000 selepas profil masa, sebelum latihan): T dipilih pada 2,000 pertama daripada grid {.75,1,2}, dilapor pada 4,000 selebihnya; CE penuh vocab dikira berketul (chunk).
- Tidak diuji: PPMI/SVD sebagai baseline kiraan, penalaan LR, bilangan dimensi lebih besar, polisemi.

## 8. Kawalan dimensi `sgns_u50` (dibekukan 8 Disember 2026 sebelum latihan; atas arahan pengguna)
Soalan: adakah SGNS meninggalkan lantai bila dimensi 50 pada data, vocab, exposure, seed, readout dan LR (.01, diwarisi daripada u6; tiada penalaan) yang sama? Satu-satunya perubahan: d = 6 → 50 (untied). Readout utama: cosine U; sekunder raw G. Kriteria: "keluar lantai" jika L95(MRR@10 − frekuensi) > 0; "dekat Word2Vec" jika MRR@10 ≥ 0.118. Tafsiran beku: jika keluar lantai, dimensi ialah punca yang mencukupi untuk lantai d=6 (bukan bukti B atau 6 spin tidak boleh); jika tidak, dimensi sahaja tidak mencukupi pada bajet ini (exposure/LR belum diasingkan). Bukan perbandingan padanan parameter dengan B.

## 9. Penalaan LR `sgns_u50` (dibekukan 17 Disember 2026 sebelum latihan; atas arahan pengguna)
Soalan: pada exposure yang sama (10 epoch × 1M pasangan berarah, 19,530 langkah), adakah LR yang lebih kecil membawa SGNS d=50 keluar lantai sinonim? Satu-satunya perubahan berbanding §8: LR.
- Grid: {.001, .003} baharu + .01 (sedia ada, §8). Seed 17, 29, 43 untuk setiap LR. Data, vocab, panel, readout, CE dev dan kod lain tidak berubah.
- **Pemilihan LR (tanpa panel WordNet):** LR dengan purata seed terendah bagi `min_T fit_mean` (2,000 pasangan dev fit, grid T sedia ada). Seri dalam 0.005 nat → LR lebih besar. Panel sinonim tidak digunakan untuk memilih.
- **Kriteria utama** pada LR terpilih, readout cosine U: "keluar lantai" jika L95(MRR@10 − frekuensi) > 0 (bootstrap kluster, kunci 20261208); "dekat Word2Vec" jika MRR@10 ≥ 0.118. Semua LR dilaporkan untuk ketelusan; LR yang tidak terpilih ialah deskriptif.
- **Tafsiran beku:** jika keluar lantai, LR .01 ialah punca lantai d=50 pada exposure ini, dan cabang 6-spin lawan lebih banyak dimensi boleh dibina atas LR itu. Jika tidak, LR dalam grid ini tidak mencukupi; punca yang tinggal ialah exposure/resipi (lihat konteks di bawah). Tiada penalaan lanjut dalam pradaftar ini.
- **Konteks (bukan run saya, direkod sebelum latihan):** `notes/W2E_WORD2VEC300_SCALE.md` melaporkan Gensim skip-gram d=300, 5 epoch atas seluruh WT103 train (≈307M perkataan efektif), seed 17: MRR@10 0.182, gain L95 +0.116. Ini menunjukkan panel boleh dicapai oleh resipi Word2Vec standard dengan exposure penuh; exposure run ini (10M pasangan) jauh lebih kecil. Run `sgns_u100` (LR .01, exposure sama) MRR@10 0.008, seed 17 sahaja.
- Kos: CPU tempatan, 6 run selari, anggaran 3–5 jam dinding.
- **Pindaan backend (17 Dis 2026, sebelum mana-mana run grid siap; atas arahan pengguna "pakai modal biar laju, run gpu"):** run CPU tempatan dihentikan sebelum epoch 1. Seluruh grid, **termasuk LR .01 dijalankan semula**, berjalan di Modal T4 (`scripts/modal_w2e_u50lr.py`, 9 kontena, imej JAX sama seperti run u100), supaya pemilihan LR membandingkan backend yang sama. Run CPU LR .01 (§8) kekal sebagai rujukan deskriptif. Penilaian (panel, CE dev, bootstrap) kekal tempatan melalui `w2e_run103.py`. Kos dijangka ≈ USD 1 (9 × ~10 min T4), had atas USD ~3.2 jika semua mencapai timeout 30 min; tiada retry.
