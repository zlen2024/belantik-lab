# Track B: skala V 5,000 → 10,000 → 30,168 (27 Disember 2026)
**Keputusan: pada V = 30,168, D 96, student momen tepat TIDAK jatuh di bawah v4 pada purata DEV (54.9 lawan 51.4; CI95 menyentuh 0, jadi "tidak kalah", bukan "menang"). Skor DEV tidak hilang apabila V membesar. Guna 28M pasangan: 14M seri pada DEV, tetapi fidelity masih .02 di bawah.**

Semua nombor **exact** (momen tepat peraturan pooled, `arm = hostavg`) kecuali baris berlabel surrogate. Tiada THRML, tiada chip. DEV sahaja: MTurk-287 (236 pasangan) dan SimVerb-dev (376); pasangan yang sama pada setiap V. CI = paired bootstrap 4,000 atas pasangan; ia tidak merangkumi variasi seed.
**Istilah.** *ppw* = jumlah pasangan latihan ÷ V. *Fidelity* = kesamaan dengan guru pada pasangan yang tidak dilatih: *rho* = Spearman, *r10* = pertindihan 10 jiran terdekat. "Teras" = 400 perkataan soalan dan 5,000 calon yang sama pada setiap V, jadi boleh dibandingkan antara V. *lr* = saiz langkah.
**Tetapan.** Guru lalai (rank 300, p .5); tau 2, b 2, s .7, k 300, separuh jiran, K 1.25, lr .4 menurun ke 0. `banned_pairs.npy` dan 10% pasangan `held` tidak dilatih. V kecil = perkataan paling kerap + semua 872 perkataan DEV (V 5,000: 4,500 kerap; V 10,000: 9,721 kerap).
## 1. DEV dan fidelity lawan pasangan setiap perkataan (lr .4)
| V | ppw rancang (sebenar) | D 96: MTurk / SimVerb / **purata** | rho / r10 teras | D 48: purata | rho / r10 teras |
|---|---|---|---|---|---|
| 5,000 | 230 (197) | 62.3 / 29.9 / **46.1** ² | .316 / .449 | 46.4 | .288 / .401 |
| 5,000 | 470 (442) | 64.4 / 35.1 / **49.8** ² | .392 / .520 | 49.0 | .355 / .467 |
| 5,000 | 930 (885) | 64.4 / 36.6 / **50.5** ² | .442 / .559 | 49.9 | .399 / .511 |
| 10,000 | 230 (221) | 66.3 / 32.3 / **49.3** | .316 / .457 | 46.7 | .292 / .412 |
| 10,000 | 470 (467) | 69.4 / 36.8 / **53.1** | .378 / .514 | 50.4 | .347 / .469 |
| 10,000 | 930 (909) | 69.0 / 38.8 / **53.9** | .420 / .553 | 51.3 | .384 / .516 |
| 30,168 | 230 (228) = 7M | 68.2 / 33.0 / **50.6** | .299 / .438 | 50.3 | .279 / .412 |
| 30,168 | 470 (464) = 14M | 70.8 / 37.7 / **54.2** ² | .347 / .493 | 51.9 | .320 / .452 |
| 30,168 | 930 (929) = 28M | 71.1 / 38.7 / **54.9** ² | .383 / .526 | 52.4 | .351 / .476 |

² = purata seed 0 dan 1; selain itu seed 0 sahaja. Pasangan dibundarkan ke bawah kepada chunk 245,760, jadi V 5,000 menerima 5–15% kurang daripada rancangan.
Rujukan pada 30,168: v4 cosine 66.8 / 36.0 / **51.4**; v4 purata ditolak 67.4 / 36.7 / **52.1**; guru 64.0 / 42.6 / **53.3**; PCA-96 guru 51.1 (r10 teras .601), PCA-48 48.2 (.484).
- **7M terlalu sedikit**: 14M − 7M = +3.6 [+1.6, +5.7] (D 96).
- **28M − 14M** = +.7 [−.3, +1.6] pada DEV (seri), tetapi rho +.036 dan r10 +.033. DEV mendatar sebelum fidelity. Corak sama pada semua V dan D (+.4 hingga +1.0 DEV, semua CI merangkumi 0).
- **Tiada kehilangan DEV pada V besar**: 30,168 − 5,000 pada 930 = +4.4 [+1.7, +7.2]. Datang daripada MTurk (71 lawan 64) dan sedikit SimVerb. Sebabnya tidak diuji.
- **Fidelity memang turun dengan V** pada ppw sama: r10 teras .559 → .553 → .526; rho .442 → .420 → .383. Bilangan pasangan setiap perkataan yang sama tidak memberi fidelity yang sama.
- **D 96 − D 48** pada 28M = +2.5 [+.4, +4.6]. D 96 kekal. PCA-96 masih lebih hampir kepada guru daripada student.
## 2. Lawan v4 pada vocabulary penuh (V 30,168)
| Student | purata | lawan v4 cosine | lawan v4 purata ditolak |
|---|---|---|---|
| D 96, 28M, lr .4 (2 seed: 54.0, 55.7) | 54.9 | +3.5 [−.0, +7.1] | +2.8 [−.5, +6.3] |
| D 96, 14M, lr .8 (2 seed: 54.3, 54.4) | 54.3 | +2.9 [−.8, +6.8] | +2.2 [−1.2, +6.0] |
| D 48, 28M (1 seed) | 52.4 | +.9 [−2.9, +5.1] | – |

Syarat berhenti PLAN bahagian 6 ("student V 30,000 < v4 pada DEV") **tidak tercetus**. Beza dengan guru +1.6 [−2.4, +5.8] ialah seri: jangan tulis student mengalahkan guru.
## 3. Learning rate, noise dan kawalan (V 30,168, D 96)
| Lengan | pasangan | purata | rho / r10 teras |
|---|---|---|---|
| lr .8, exact (2 seed) | 14M | 54.3 | .365 / .508 |
| lr .8, exact (seed 0; lr .4 seed 0 = 54.0) | 28M | 54.4 | .387 / .527 |
| lr −17, **surrogate** (seed 0) | 14M | 53.4 | .358 / .489 |
| Word2Vec dot product, lr .2 (seed 0) | 14M | 52.2 | .374 / .511 |
| K = 0, lr 1.6, tetapan lalai (seed 0) | 14M | 37.0 | .212 / .301 |

- lr .8 menutup kira-kira separuh jurang fidelity 14M → 28M. Pada 28M, lr .8 dan .4 seri: kekal .4.
- Surrogate − exact = −.9 [−2.6, +.6]: noise kecil pada V besar juga.
- **Jangan baca K = 0 di sini sebagai bukti rantai.** Lengan ini tidak ditala. Log Track D pada V 5,000 menunjukkan K = 0 naik ke 53.4 dengan sasaran lain (yhi .5, s 1.8, half .3), jadi jurang sebenar mungkin jauh lebih kecil. Resipi K = 0 Track D perlu diulang pada V 30,168 sebelum gate K 1.25 − K 0 ≥ 3 diputuskan.
- Pooled lawan Word2Vec: +2.1 [−.7, +5.2], seri; lr Word2Vec juga tidak ditala di sini.
- Kesan `banned_pairs`: V 5,000 dengan pasangan itu dibenarkan 51.5 lawan 50.6 (seed 0). Jadi larangan bukan sebab utama nombor pelan (54–55 pada V 5,000) tidak berulang di sini. Guru juga berbeza (PCA atas 30,168, bukan 5,000 baris); itu calon sebab, belum diuji.
## 4. Memori dan masa
- Jadual jiran k 300: int32 36 MB + cdf float64 72 MB. **cdf mesti kekal float64**: ia menyimpan nombor baris + kebarangkalian, dan float32 pada baris 30,000 hanya ada langkah .002.
- `Teacher.draw` asal mencapai 1.25 GB kerana mendarab 245,760 baris sekali gus. Dua job pertama saya melebihi had 900 MB sebelum dibaiki. Versi blok dalam `sc.py`: puncak 717 MB (sekali 825 MB).
- 28M pasangan D 96 = 114 chunk, kira-kira 240–270 s pada CPU berkongsi, dengan checkpoint setiap 4 chunk. Sambungan antara job berfungsi; kesamaan bit tidak diuji.
## Cadangan (satu)
**28M pasangan (ppw ~930), D = 96, lr .4 (integer: LSB 2^-18), k 300, V 30,168.** Peraturan pelan memilih 14M hanya jika DEV dalam 1 mata **dan** fidelity dalam .01. DEV lulus (+.6 lawan 14M lr .8), fidelity gagal (.018 rho, .018 r10). Kos anggaran PLAN: USD .55 setiap run K 1.25, bukan .28.
Jika bajet mengecil: **14M dengan lr .8 (LSB 2^-17)**, bukan 14M dengan lr .4. Jangan kurang daripada 14M.
## Risiko
- Hanya 1–2 seed; seed 0 dan 1 berbeza 1.7–2.0 mata pada V 30,168, lr .4. Kelebihan atas v4 belum selesai secara statistik.
- LSB 2^-18 dengan 28M belum dijalankan sebagai surrogate pada V 30,168; hanya 2^-17 dengan 14M diuji. Sampel THRML pooled ialah soalan Track C.
- Jika Track D menukar b, s, half atau tau, lengkung ppw ini perlu disemak semula dengan satu run V 30,168.
- DEV hanya 872 perkataan. Fidelity yang lebih tinggi pada 28M tidak terbukti menaikkan skor manusia.

Fail: `.tmp/tracks5/B/{sc.py, boot.py, loop.sh, res.jsonl, j*.log}`.
