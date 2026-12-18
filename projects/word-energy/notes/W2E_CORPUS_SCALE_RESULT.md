# Hasil skala corpus WikiText-103 (8 Disember 2026): kawalan sensitif, model 6-dimensi di lantai

Pradaftar `W2E_CORPUS_SCALE_PREREG.md`. Dev sahaja; verdict lama tidak diubah. CPU tempatan; tiada cloud, commit, push atau upload. SemCor/holdout/GATE/PW-EVAL/eval_* tidak dibuka.

## 1. Gate
- Corpus: WT103 train (hash dalam `data/wikitext103/SOURCE.json`), 612 artikel WT2-train dikeluarkan; 27,859 artikel, 81.3M token. Kebebasan hanya pada peringkat artikel, jadi dev.
- Liputan gold asal (476): 5k .307, 10k .437, 20k .607, 30k .689, 50k .777, 75k .845 (59 anchor layak), 100k .874 (59), **150k .912 (60)**. V terpilih = 150k (min_count 5). Siling corpus: 95.2% gold ada ≥1, 91.6% ≥5.
- Kekerapan gold dalam vocab 150k: median 548; 6.9% < 20, 16.1% < 50.

## 2. Kawalan Word2Vec pretrained [Ukur]
GoogleNews-vectors-negative300.bin (sha256 `6cb30ecf…c0f8e`, 3,644,258,522 bait). 52.7% calon vocab OOV, 1/60 anchor OOV, 1.2% gold OOV. MRR@10 **0.2356**, Hit@10 0.483, Recall@10 0.164; frekuensi 0.0017/0.017/0.008. Gain MRR@10 +0.234, L95 +0.170. Kriteria beku lulus: panel dan evaluator sensitif.

## 3. Latihan (10M pasangan berarah, 19,530 langkah, 3 seed, V=150k) [Ukur]
| Lengan | Readout | MRR@10 (purata seed) | Hit@10 | gain vs frekuensi (L95) |
|---|---|---|---|---|
| sgns_u6 | cosine U | 0.000 | 0.000 | −0.0017 (−0.005) |
| sgns_u6 | raw G | 0.000 | 0.000 | sama |
| B | Hellinger | 0.000 | 0.000 | −0.0017 (−0.005) |
| B | raw G | 0.0167 (seed .006/.008/.036) | 0.028 | +0.015 (−0.0005) |
| sgns_sb11 | cosine U | 0.0115 | 0.028 | +0.0098 (0.000) |
| sgns_sb11 | raw G | 0.0019 | 0.006 | +0.0002 (−0.004) |
Pretrained 0.2356; ambang "dekat Word2Vec" 0.118. **Tiada lengan melepasi lantai (L95 gain > 0) pada readout utama, dan tiada yang dekat 0.118.**

Beza berpasangan (kluster, 47): B Hellinger − sgns_u6 cosine = 0.000 [0, 0] (kedua-duanya sifar); B Hellinger − sgns_sb11 cosine = −0.0115 [−0.023, −0.003]; B raw G − sgns_u6 raw G = +0.0167 [+0.002, +0.028] (kecil, tiada Hit tinggi; hanya seed 43 bermakna).

CE jiran (6,000 pasangan dev; T dipilih pada 2,000, dilapor pada 4,000; T* = 1 semua): unigram 7.5645; sgns_u6 7.4517–7.4591; B 7.4679–7.4752; sgns_sb11 7.3594–7.3639 (terbaik). Urutan sama seperti WT2: sb11 < u6 < B.

## 4. Tafsiran
- [Ukur] Ujian sinonim WordNet pada V=150k mampu memisahkan embedding sebenar (0.236) daripada baseline (0.002).
- [Ukur] SGNS 6-dimensi dan Word2Energy 6-spin, pada bajet ini, tidak menemui sinonim: pertanyaan "Word2Energy boleh mengejar Word2Vec" tidak dapat dijawab kerana baseline SGNS yang dipadankan pun di lantai. Ini bukan bukti B lebih buruk atau lebih baik.
- [Inferens, tidak diasingkan] Sebab mungkin dimensi 6, exposure (10M daripada 155M pasangan sah; 3.5M pasangan berbeza), LR tidak ditala semula, atau 150k vocab dengan 6 parameter/perkataan. Tiada kawalan yang membezakan sebab ini.
- B secara konsisten ketinggalan sgns_u6 pada CE jiran (+0.012) seperti pada WT2 (+0.039 → jurang mengecil ke 0.012 nats pada skala ini [Inferens daripada dua corpus berbeza, bukan eksperimen terkawal]).

## 5. Had
LR diwarisi tanpa penalaan; pair CE hanya 4,000 pasangan; tiada baseline PPMI/SVD; vocab dipilih daripada kiraan termasuk artikel dev; satu pelaksanaan pair-sampling (seed 17) untuk semua seed; polisemi tidak diuji; tiada hardware/THRML/cip.

## 6. Tindakan terhad seterusnya (perlu pradaftar baharu)
Kawalan pengasingan: SGNS untied d = 50 atau 100 pada data/exposure sama untuk melihat sama ada SGNS meninggalkan lantai; jika ya, dimensi ialah punca dan eksperimen 6 lawan lebih banyak spin bermakna; jika tidak, exposure/LR ialah punca.

Artifak: `experiments/w2e/corpus103/` (`runs/`, `analysis103.json`, `control_w2v.json`, `coverage.json`, `logs/`), skrip `scripts/w2e_*103*.py`, `w2e_corpus_cov.py`, `w2e_control_w2v.py`.

## 7. Kawalan dimensi `sgns_u50` (17 Disember 2026; pradaftar §8) [Ukur]
- Run dihentikan oleh pengguna selepas epoch 2 (8 Dis) dan disambung daripada checkpoint epoch 2 (17 Dis); tiada langkah berulang (resume bitwise sedia ada).
- Sinonim (150k calon, 60 anchor): **MRR@10 0.000 pada semua 3 seed** untuk cosine U dan raw G; gain lawan frekuensi −0.0017 (L95 −0.005). sgns_u50 − sgns_u6 = 0.000 [0, 0]. **Tidak keluar lantai.** Mengikut tafsiran beku: dimensi sahaja tidak mencukupi pada bajet ini; exposure/LR belum diasingkan.
- CE jiran (4,000 pasangan): 7.453–7.458 (T* = 2), hampir sama dengan u6 (7.452–7.459); sb11 kekal terbaik (7.36).
- Loss latihan pada pasangan segar setiap epoch **naik** daripada 2.419 (epoch 2) ke 2.467 (epoch 10), lebih tinggi daripada u6 (2.350). Norma baris U: 100 perkataan paling kerap 1.51, perkataan pangkat 15k–20k 4.99 (u6: 0.98 / 1.68).

## 8. Diagnostik eksploratori (bukan pradaftar, bukan gate)
- Calon dihadkan kepada 20k perkataan paling kerap (56 anchor): B 0.000, u6 0.000–0.003, sb11 0.004–0.033, u50 0.000 MRR@10. Lantai bukan semata-mata disebabkan perkataan jarang yang tidak terlatih membanjiri top-10.
- Jiran terdekat u50 (seed 17, top-20k) menunjukkan struktur kategori untuk perkataan sangat kerap (january → november, july, december, september, february…), jadi pipeline latihan dan readout berfungsi; tetapi bukan sinonim (king → pope, cyril, garter…; france → aleppo, gloucestershire…).
- [Inferens] Norma besar pada perkataan pertengahan dan loss held-out yang naik konsisten dengan LR .01 terlalu tinggi untuk d = 50 dengan Adam padat (overfit pasangan pertama dilihat). Belum diuji.

## 9. Kesimpulan terkini
Panel WordNet pada V = 150k sah (pretrained 0.236). Pada bajet tempatan ini (10M pasangan, 3% daripada pasangan sah, LR diwarisi), tiada SGNS (d = 6, 50, sb11) atau Word2Energy 6-spin yang keluar lantai sinonim. Soalan "Word2Energy lawan Word2Vec" masih tidak boleh dijawab kerana baseline sendiri tidak belajar sinonim. Tindakan terhad seterusnya: pradaftar satu kawalan SGNS d = 50 dengan penalaan LR pada pasangan dev (grid kecil, mis. .001/.003) dan exposure lebih besar, atau terima bajet ini sebagai had dan hentikan cabang sinonim.

## 10. Penalaan LR `sgns_u50` (17 Disember 2026; pradaftar §9) [Ukur]
- Latihan: Modal T4, app `ap-q5xbkFrTcrvrvxTwEkkfI7`, 9 kontena (LR {.001, .003, .01} × seed {17, 29, 43}), 515–614 s setiap run, tiada retry, data SHA `a2f7b130…` disahkan dalam kontena. Penilaian (panel, CE dev, bootstrap) tempatan. Run CPU tempatan dihentikan sebelum epoch 1 (pindaan backend dalam §9).
- **Kesetaraan backend:** LR .01 GPU lawan CPU (§7): loss akhir 2.4678/2.4664/2.4665 lawan 2.4678/2.4664/2.4665; CE fit seed 17 7.4451 kedua-duanya; MRR@10 0.000 kedua-duanya.

| LR | CE dev fit (purata) | CE lapor T* | loss akhir | MRR@10 cosine U (s17/s29/s43) | purata | Hit@10 | gain lawan frekuensi [L95, U95] |
|---|---|---|---|---|---|---|---|
| .001 | 7.3255 | 7.293–7.297 | 2.254 | 0.050 / 0.045 / 0.058 | 0.051 | 0.111 | +0.049 [+0.022, +0.084] |
| **.003 (terpilih)** | **7.2858** | 7.270–7.278 | 2.232 | 0.011 / 0.020 / 0.024 | **0.018** | 0.083 | **+0.017 [+0.006, +0.030]** |
| .01 | 7.4594 | 7.453–7.458 | 2.467 | 0.000 / 0.000 / 0.000 | 0.000 | 0.000 | −0.002 [−0.005, 0.000] |

- Raw G: semua LR ≤ 0.008 MRR@10, L95 < 0.
- **Keputusan utama (beku):** LR terpilih mengikut CE dev = .003. L95 gain = +0.006 > 0 → **keluar lantai**. MRR@10 0.018 < 0.118 → **tidak dekat Word2Vec**. Mengikut tafsiran beku: LR .01 ialah punca lantai d = 50 pada exposure ini.
- **Deskriptif (bukan kriteria):** LR .001 memberi MRR sinonim ~3× lebih tinggi walaupun CE dev lebih buruk; CE jiran dan sinonim tidak memilih LR yang sama. .001 ialah hujung bawah grid, jadi LR lebih kecil mungkin lebih baik untuk sinonim; tidak ditala lanjut (§9: tiada penalaan lanjut).
- Konteks (bukan run saya): Gensim d = 300 penuh WT103 MRR@10 0.182 (`notes/W2E_WORD2VEC300_SCALE.md`). Jurang 0.018 → 0.182 konsisten dengan exposure (10M pasangan lawan ~307M perkataan efektif × tetingkap) dan resipi; tidak diasingkan.
- MLflow: `cbe04a60134b4deaa1098a9c6adce738` (anak kepada `2d36fea6…`).
- Artifak: `runs/sgns_u50_s*_lr*_gpu/`, `lrgrid_u50_gpu.json`, `scripts/modal_w2e_u50lr.py`, `scripts/w2e_lrgrid103.py`, log `logs/modal_u50lr.log`, `logs/eval_u50_*_gpu.log`.

## 11. Kesimpulan terkini (menggantikan §9)
Dengan LR yang ditala pada dev, SGNS d = 50 kini **keluar lantai sinonim** pada bajet 10M pasangan (MRR@10 0.018, L95 +0.006), tetapi jauh di bawah ambang Word2Vec (0.118). Lantai §7 disebabkan LR .01, bukan dimensi semata-mata. Lengan Word2Energy B dan SGNS d = 6 masih dilatih pada LR diwarisi (.03/.01) dan berada di lantai; perbandingan adil 6 spin lawan d = 50 kini memerlukan penalaan LR yang sama (grid dev yang sama) untuk B dan u6, kemudian perbandingan berpasangan pada panel. Verdict lama (H1 INCONCLUSIVE, H2 STOP, R0 INCONCLUSIVE) tidak berubah.
