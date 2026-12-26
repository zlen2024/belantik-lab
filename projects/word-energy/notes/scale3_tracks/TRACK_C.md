# TRACK C: label guru dalam peraturan spin integer, dan warm start

26 Disember 2026. Simulator, bukan chip. TEST, SemCor, holdout dan benchmark manusia tidak dibuka. Garis DISTILL.

**Verdict: guru boleh masuk tanpa host mendarab. Cara termurah ialah melukis pasangan positif daripada guru, dengan peraturan asal; label lembut tidak memberi manfaat latihan yang diukur. Warm start memberi hampir semua mutu guru sebelum latihan. Latihan spin hanya menambah maklumat corpus. Rantai membantu latihan itu, tetapi coupling TIDAK penting untuk menyimpan maklumat guru.**

## Istilah
- **Hub**: spin y_b yang merumuskan satu wheel (3 dimensi). n_b = kiraan +1 dalam 8 bacaan; P_b = kebarangkaliannya.
- **Δ** = kiraan spin hub dikunci +1 tolak hub dikunci −1. **p** = label lembut guru. **Residual** = n − L.
- **Warm start**: field awal disalin daripada guru yang diunjurkan. **PCA**: unjuran linear klasik ke 48 dimensi.
- **Gain** = AUC − .5. **Surrogate** = momen tepat + model noise kiraan, bukan sampel THRML.

## 1. Gradient
Loss = −p log P(semua +1) − (1−p) log P(semua −1). Maka dLoss/dθ dalam wheel b = **(P_b − p)(E₊ − E₋)**. Ia linear dalam p, jadi mana-mana label integer L yang bebas daripada n dan Δ, dengan E[L] = 8p, memberi gradient tidak bias: tambah atau tolak Δ sebanyak |n − L| kali.
- **Melukis positif daripada guru sudah sama dengan "satu bit setiap pasangan"**: bagi pasangan daripada campuran 1 positif + 5 negatif, P(label = 1 | w, v) = P_T/(P_T + 5P_n) = p.
- **Label daripada hub guru**: L_b = n_b^T memberi (P_b^S − P_b^T)(E₊ − E₋), iaitu gradient tepat cross entropy antara taburan hub guru dan pelajar.
- **Tilt logit**: tolak z/M (z = log-odds guru, M = 16) daripada log-odds setiap hub (z/2M daripada field-nya) dan buang field asas; label tetap 4 daripada 8.

Enumeration tepat (D = 6, 2 wheel, 16,384 keadaan, 5 pasangan): ralat maksimum lawan beza terhingga 4e-11 (p), 2e-11 (hub guru), 2e-11 (tilt).

## 2. Noise pilihan label
THRML, D = 48, K = 1.25, 384 pasangan, S = 512, 6 ulangan, field terlatih seed 0. Var label dalam unit p². "Noise" = varians gradient ×10⁻³.

| Label | Slope ± SE | Var label | Noise | Kerja label |
|---|---|---|---|---|
| a1 satu bit setiap pasangan | 1.006 ± .009 | .032 | 5.4 | tiada sweep |
| a2 satu bit setiap hub | .998 ± .003 | .036 | 5.7 | tiada sweep |
| a3 satu bit setiap bacaan | .995 ± .003 | .0045 | 3.4 | host perlu p |
| b1 round(8p) | 1.009 ± .003 | .0005 | 3.1 | host perlu p; bias pembundaran |
| b2 floor(8p + U) | .999 ± .004 | .0012 | 3.1 | host perlu p |
| p tepat (host mendarab) | .998 ± .003 | 0 | 3.0 | rujukan |
| c1 hub guru, graf kedua (sasaran P_T) | .965 ± .011 | .046 | 5.8 | +1,536 sweep |
| c2 overlap spin, 1 / 4 / 16 sweep (sasaran sendiri) | .946 / 1.003 / .995 | .019 / .012 / .006 | 3.9 / 3.5 / 3.1 | +136 / 160 / 256 sweep |
| d tilt logit, label 4/8 (sasaran sendiri) | .994 ± .005 | 0 | 2.6 | host perlu z |

- Sasaran c1, c2 dan d berbeza, jadi noise-nya tidak boleh disusun terus dengan a dan b.
- Slope c2 pada 1 sweep rendah; sasarannya dianggar daripada 64 bit sahaja, jadi sebahagiannya mungkin noise sasaran [inferens].
- Pada field warm start (4 ulangan): slope 1.02–1.04 bagi a dan b (SE .011–.013), 1.000 bagi c2 4 sweep, .981 bagi d; c1 sangat bising (noise/isyarat 5.4).
- Satu pasangan sudah memakai 2,592 sweep (1,536 bebas + 1,056 dikunci). Noise bacaan hub (2.4) dan Δ (.7) kekal walaupun p tepat.
- **Paling murah: a1.** Noise + isyarat² setiap pasangan 22.1 lawan 19.8 bagi b2, jadi label lembut menjimatkan paling banyak kira-kira 10% pasangan [inferens].

**Guru sebagai spin (c2):** 300 dimensi Google News penuh pada program `spin_read_v1`. Bit = [kiraan b − a > θ]. Host hanya membilang dan membanding dengan ambang. Logit bit berkorelasi .97–.98 dengan cosine guru. Suhu τ setara .196 / .131 / .070 pada 1 / 4 / 16 sweep, jadi bilangan sweep mengawal ketajaman guru. Host masih menulis field guru dan memilih θ daripada kuantil.

## 3. Regress skor terus
- Squared loss ½(S − z)² memberi (S − z)·dS/dθ, iaitu hasil darab dua anggaran. Dengan residual integer ia boleh dibuat sebagai |S − z| penambahan, tetapi bilangannya tidak terhad kepada 8 [terbitan; tidak dijalankan].
- **Tilt logit mengelakkan pendaraban**: residual P(u − z/M) − ½, paling banyak 4 penambahan Δ bagi setiap hub. Ia menyamai regress jumlah skor hanya apabila K besar; pada K = 0 setiap wheel meregres sendiri [terbitan].
- Dalam latihan ia kalah (jadual 4a): ρ .446 lawan .573 bagi label keras.

## 4. Warm start
Surrogate, V = 5,000, D = 48, guru Google News, 1M positif, 5 negatif, LSB 2^-14, S0 = 128. Field awal kedua-dua jadual = .5√D × PCA48 guru, diputar rawak. 10% pasangan perkataan tidak pernah dilatih.
"Guru" = gain pasangan guru yang disimpan; "Corpus" = gain DEV; ρ = Spearman skor lawan cosine guru; R@10 = jiran guru ditemui oleh cosine field (termasuk pasangan yang dilatih).

**4a. Pasangan guru sahaja (τ = .05, seed 0)**

| Lengan | Guru | Corpus | ρ | R@10 |
|---|---|---|---|---|
| **PCA48, dot product (klasik)** | .418 | .0688 | .845 | .543 |
| **Warm start, tiada latihan, K = 1.25** | .418 | .0685 | .838 | .543 |
| Warm start, tiada latihan, K = 0 | .418 | .0688 | .840 | .543 |
| + label keras, K = 1.25 | .420 | .0441 | .573 | .556 |
| + round(8p), K = 1.25 | .418 | .0450 | .587 | .556 |
| + bit overlap (model, τ .07), K = 1.25 | .423 | .0498 | .614 | .562 |
| + tilt logit, K = 1.25 | .416 | .0430 | .446 | .530 |
| + label keras, K = 0 | .390 | .0428 | .501 | .481 |
| + label keras, J = 0 | 0 | 0 | 0 | **.529** |
| + Word2Vec, lr .05 | .431 | .0459 | .635 | .597 |
| Mula rawak, 4.8M: spin K = 1.25, S0 512 / Word2Vec | .373 / .394 | .021 / .032 | .228 / .249 | .447 / .540 |

S0 = 32 kurang merosakkan (Corpus .0612, Guru .424); S0 = 512 lebih merosakkan (.0364, .408). τ = .1 tidak membaiki Corpus (.0447). Di situ label lembut lebih teruk daripada label keras (Guru .393 round, .397 floor(8p + U), lawan .421), jadi pembundaran bukan punca utama. Mungkin p tidak konsisten bagi pasangan di luar 1,000 jiran yang dilukis [inferens]; label lembut pada τ .1 belum diuji dengan adil.

**4b. Dengan corpus, dari warm start, 3 seed (purata)**

| Lengan | Guru | Corpus | ρ | R@10 |
|---|---|---|---|---|
| **50% corpus + 50% guru, K = 1.25** | .418 | **.0845** | .656 | .560 |
| Sama, K = 0 | .389 | .0667 | .583 | .511 |
| Sama, J = 0 (2 seed) | 0 | 0 | 0 | **.529** |
| Sama, Word2Vec, lr .05 | .421 | **.0923** | .715 | .569 |
| Corpus sahaja, K = 1.25 | .338 | .0918 | .663 | .463 |
| Corpus sahaja, K = 0 (2 seed) | .253 | .0600 | .564 | .416 |
| Corpus sahaja, mula rawak, 1M (seed 0) | .018 | .0444 | .070 | .028 |

Setiap seed: kesan rantai campuran pada Corpus +.0170 / +.0184 / +.0181.

## Tafsiran
- **Adakah latihan menambah sesuatu?** Pasangan guru sahaja: tidak; Guru seri, Corpus dan ρ jatuh. Dengan corpus: ya, .0685 → .0845 sambil Guru kekal, tetapi ρ turun .838 → .656.
- Warm start + 1M pasangan corpus (.0918) menyamai surrogate dari kosong dengan 4.8M (.0914, seed 0).
- **PCA menang** untuk meniru guru (ρ .845). **Word2Vec menang** dalam campuran.
- **Coupling:** J = 0 gagal hanya apabila dibaca oleh hub. Cosine field-nya masih R@10 .529, kerana guru sudah disalin. Jangan dakwa coupling penting berdasarkan J = 0 selepas warm start. Bukti yang sah ialah peningkatan melebihi warm start, dan K = 1.25 lawan K = 0.
- K = 0 memakai S0 yang sama, tidak ditala; sebahagian kesan rantai mungkin saiz langkah.

## Resipi yang dicadangkan (satu)
1. Field awal: PCA48 guru berpusat dan dinormalkan, putaran rawak, × .5√48, kedua-dua jadual. Label sebagai **warm start**.
2. Data: 50% pasangan corpus, 50% positif dilukis daripada softmax(cos/.05) atas 200 jiran; 5 negatif; label keras.
3. `big.py` "reads" tanpa perubahan peraturan: K = 1.25, J = 1, 8 bacaan, LSB 2^-14, **S0 = 128** menurun ke 8, 1M positif.
4. Kawalan wajib: warm start tanpa latihan, PCA, Word2Vec dari warm start sama, K = 0 yang ditala, dan J = 0 dibaca dengan **cosine** juga.

Jika keputusan utama mesti tanpa salinan guru, mula rawak dengan campuran yang sama; lengan itu **belum diuji di sini**.

**Kos:** kira-kira 1/5 bilangan pasangan run 4.8M; dengan USD .27 setiap run, ≤ USD .06 setiap seed [inferens; tidak dijalankan]. Bit overlap menambah ~6% sweep dan hanya perlu jika host tidak boleh melukis jiran guru.

## Risiko
- Semua latihan ialah surrogate. THRML hanya mengesahkan gradient setiap pasangan, S = 512; S = 8–128 tidak disemak dengan THRML di sini.
- Jadual 4a satu seed. S0, α dan τ dipilih atau dilihat pada DEV yang sama.
- Host masih mengira softmax guru, PCA dan P(y) semasa menilai. Penempatan graf guru 300D pada Z1: tidak diketahui.

## Apa yang memalsukannya
- Run THRML resipi memberi Corpus ≤ .0685, atau Guru < .40: latihan spin tidak menambah apa-apa pada warm start.
- K = 0 dengan S0 ditala mencapai ≥ .0845: rantai tidak diperlukan.
- Label lembut mengalahkan label keras melebihi noise seed: cadangan a1 salah.

Kod: `.tmp/tracks3/C/{tea,fix,fix_warm,tr,tr2,tr3}.py`; nombor mentah: `runs/{fix.json,fix_warm.json,tr.jsonl}`.
