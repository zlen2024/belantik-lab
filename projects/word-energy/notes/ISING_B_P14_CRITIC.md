# Critic Pindaan 14 R3 (putaran θ pecahan guru, IB2-distill)

- **Tarikh:** 28 November 2026. **Branch:** `sense-mechanism-gate` (HEAD `4d9a798`, tree kotor: fail baharu critic ini dan fail tidak dijejak sedia ada).
- **Peranan:** critic skeptikal (AGENT.md "Critic checkpoint"), dipanggil kerana **seed berselisih**.
- **Dibaca:** protokol §14 (`35b7cba`), `scripts/run_ising_b_rotation.py` dan `tests/test_ising_b_rotation.py` (`c8a37ef`), `scripts/run_ising_b_distill.py` (`distilled_params`, `fit_distill`), `word_energy/ising_selector_b.py`, `notes/ISING_B_RESULTS.md` (bahagian P13–P14), `notes/ISING_B_P13_CRITIC.md`, run keputusan `c7f07cf106944eaaaa25cad444aa8459` dan 12 run titik `ising-b-r3-rot{θ}-seed{s}` (teacher/init/checkpoint, hash disemak), gate P10 `c40657b8…`.
- **Persekitaran:** rujukan klasik CPU (enumerasi tepat). Bukan THRML, bukan hardware.
- **Diagnostik post hoc** (scratch `p14critic\`, run MLflow `ising-b-r3-p14-critic`): SemCor, holdout dan window EVAL beku **tidak dibaca**; nilai EVAL hanya daripada `results.json` yang sudah dilog. Ukuran baharu pada **window generator segar** (seed 99991, 300/center; perpustakaan critic P13). Latihan baharu hanya pada TRAIN dengan resipi beku: 12 titik penuh (distill + IB2d0) dengan draw r segar, dan 12 latihan IB2d0 dengan pertukaran seed pengoptimuman. **Verdict beku `ib_tracks_teacher` tidak diubah.**

## 1. Kritik eksperimen

**Ringkas: tiada bug. Tetapi tombol putaran tidak menghasilkan "guru sense separa" yang bersih, dan pelajar IB2d0 tidak menerima pecahan guru langsung. Perselisihan seed kebanyakannya datang daripada code distill yang bergantung pada draw r (dan seed guru/distill), bukan daripada pengoptimuman IB atau r yang "adversarial".**

### 1a. Semakan bug — tiada
- [Ukur] `A_0` dalam run keputusan = AUC_bal 50:50 IB2 gate P10 tepat (.624158 / .616917 / .663886), jadi draw pasangan P10 dihasilkan semula.
- [Ukur] Bagi 12 titik: `init.npz` κ = draw P10 `.01·N` (beza maksimum 0.0), π = 0; `teacher.npz` = `rotate_teacher(B2, θ, s)` (beza 0.0); `e`, `b`, `pi` tidak berubah. Hash sepadan (`load_point`).
- [Ukur] Nilai pada window segar mengulangi EVAL dengan rapat (contohnya 17:45 A_S .864 vs EVAL .861; 29:65 .593 vs .575).
- Ralat dokumen kecil: ISING_B_RESULTS (P14) menulis "daripada 20 center 50:50"; sebenarnya **10** center 50:50 (G50; B2 penuh menyelesaikan 7/10).

### 1b. Apa yang sebenarnya diwarisi pelajar
- [Ukur, kod] `distilled_params(..., 'IB2d0')` **membuang** pecahan yang di-distill: κ diganti dengan draw P10 dan π = 0. Pelajar hanya mewarisi **code Ising6 setiap cue (`biases`, `internal`, `b`) dan titik tengah `a`**. Jadi θ hanya sampai kepada pelajar melalui code yang dipasang untuk menghasilkan semula dua komponen yang diputar; arah pecahan dipelajari semula daripada data TRAIN.
- [Lean] Q1 (`rot_norm_sq`, `rot_inner_u`, `rot_midpoint`): dalam ruang `t` 21-d, putaran mengekalkan titik tengah dan |Δ| dan sudut dengan arah asal = θ, seperti reka bentuk. Tetapi ini geometri dalam ruang `t`, bukan ruang emisi: `e·t` bukan isometri.
- [Ukur] **Guru diputar bukan "guru sense yang lemah"; ia guru yang emisinya rosak.** TV komponen *naik* dengan θ (.80 → .84, berbanding .75 asal), jadi magnitud pecahan dalam ruang emisi kekal besar tetapi arahnya bercampur dengan arah palsu r; leverage emisi r/u ≈ .83–.85 (sama bagi semua seed). CE pelajar − guru −.43 hingga −1.05 nats: guru meramal cue dengan buruk dan pelajar membaikinya pada TRAIN.
- [Ukur] Penjajaran emisi dengan arah sense generator (|korelasi berwajaran| log-ratio komponen vs log-ratio sense sebenar, purata 10 center, window segar): guru asal .66–.67; guru diputar .54/.46/.36/.23 (θ 45/55/65/75, seed 17). Pelajar lebih sejajar daripada guru dalam 9/12 titik (contohnya 17:75 .23 → .41; 43:75 .23 → .35), tetapi sentiasa jauh di bawah guru asal. corr(A_S, penjajaran pelajar) = .99; corr(A_S, A_T) = .72.
- [Inferens] Jadi yang diukur bukan "H_add vs H_copy" yang bersih, tetapi perkara ketiga: **H_refit** — code yang di-distill membawa asas yang mengandungi sebahagian arah sense (cos θ), dan latihan IB pada data menyesuaikan semula pecahan dalam asas itu. Kejayaannya bergantung pada code, bukan pada A_T secara langsung. Ini ialah keupayaan IB sendiri yang dimulakan dari titik yang lebih baik, bukan penguatan pecahan guru.
- [Ukur, lemah] Ujian "kebolehcapaian" (code pelajar dibekukan, hanya medan `t` di-fit kepada guru asal): A_reach .57–.77, corr dengan A_S .84; tetapi fit kurang padan (KL .82–1.27 berbanding objektif distill ≈ .11), jadi ia hanya petunjuk, tidak menentukan.

### 1c. Perselisihan seed: draw r, pengoptimuman, atau struktur?
- [Ukur] **Pertukaran seed pengoptimuman** (code `init.npz` seed s_code yang dilog, κ dan susunan batch seed s_opt; θ = 55/65): A_S hampir tidak bergantung pada s_opt (julat dalam baris ≤ .05, kebanyakannya ≤ .03), tetapi bergantung kuat pada s_code. Contohnya θ = 65: code 29 → .559/.593/.579; code 17 → .730/.760/.719. Bersama dengan draw κ (≤ .006, critic P13): **hasil pelajar ditentukan oleh code distill.**
- [Ukur] **Draw r segar** (2 draw tambahan `SeedSequence([99991, 14, s, k])` × θ 55/65 × 3 seed; titik penuh, window segar). Δ = A_S − A_T:

| seed | r asal (55, 65) | r k=1 (55, 65) | r k=2 (55, 65) | min |
|---|---|---|---|---|
| 17 | −.001, +.098 | +.054, +.044 | +.074, +.042 | **+.052** |
| 29 | −.039, −.046 | −.057, −.022 | +.061, +.063 | −.007 |
| 43 | +.013, +.032 | −.072, +.006 | −.079, −.031 | −.022 |

- [Ukur] r seed 29 **bukan** adversarial: dengan draw k=2, seed 29 memberi +.06 pada kedua-dua θ. Seed 43, yang positif dengan r asal, menjadi negatif dengan r baharu. Min keseluruhan 18 titik = **+.008**; SD dalam seed = .045 (≈ satu center). Kesan seed (ANOVA, permutasi): F = 4.4, p ≈ .04, didorong oleh seed 17 sahaja (6/6 ≥ −.001). SD A_T guru sahaja atas 10 draw r: .010–.021.
- [Inferens] Perselisihan dalam run beku = sebahagian besar **kepekaan code terhadap draw r** (satu draw setiap seed, dikongsi merentas θ, jadi 3 titik separa setiap seed tidak bebas), ditambah kesan seed 17 yang mungkin nyata (guru B2 seed 17 atau kunci restart distill `1000·s + r`) tetapi post hoc, satu seed, p ≈ .04. Ia bukan hingar pengoptimuman.

### 1d. Margin dan bimodaliti
- [Lean] Q2 (`flip_bound`, `flips_needed`): min separa ialah purata atas 9 × 10 = 90 AUC per center; untuk menutup jurang .015 antara +.015 yang diperhatikan dan margin .03 dengan flip ≤ .5 setiap center, sekurang-kurangnya **3** flip center diperlukan. Q3: min terkumpul = min daripada min seed (+.065 − .031 + .012)/3 = +.0153 < .03.
- [Ukur] CI90 bootstrap kluster seed bagi min Δ separa EVAL: [−.017, +.047]. Ia meliputi 0 dan .03. Aturan beku memberi verdict yang betul secara prosedur, tetapi kuasa statistiknya rendah: kedua-dua H_copy+b dan H_add kecil (≈ +.03) masih serasi dengan data.

**Jawapan 1:** Tiada bug; A_0 dan draw pasangan betul. Dua artefak reka bentuk: (i) IB2d0 tidak mewarisi pecahan guru, hanya code, jadi θ menguji kualiti asas code, bukan penyalinan pecahan; (ii) satu draw r setiap seed, dikongsi merentas θ, menjadikan 3 titik separa setiap seed berkorelasi. Perselisihan seed kebanyakannya kepekaan code terhadap r, bukan r yang adversarial dan bukan pengoptimuman.

## 2. Kritik hipotesis

- [Ukur] **Secara purata, tiada penguatan.** 18 titik window segar pada θ 55/65 (A_T .63–.74): min Δ +.008 (SD .045). Run beku: +.015, CI90 [−.017, +.047]. Ramalan H_add (Δ ≥ +.03 merentas julat separa) **gagal**; ramalan H_copy+b (Δ ≈ 0 ± satu center) tidak ditolak.
- [Ukur] **Bila maklumat guru membantu:** A_S − A_0 (EVAL) positif dalam semua 6 titik θ ≤ 55 (+.05 hingga +.24), bercampur pada θ = 65 (+.09/−.04/+.03) dan θ = 75 (+.05/−.05/−.02). Jadi pelajar mengalahkan IB dari kosong hanya apabila A_T ≳ .70. Di bawahnya pelajar ≈ IB dari kosong ± satu center.
- [Ukur] OLS EVAL (12 titik): `A_S − .5 = .71(A_T − .5) + .076`. Pintasan .076 ≈ separuh keupayaan IB dari kosong (A_0 − .5 ≈ .12–.16).
- [Inferens] **Jawapan:** latihan IB *kadang-kadang* membaiki guru separa (sehingga 4 center yang guru tidak selesaikan; penjajaran emisi naik dalam 9/12 titik), tetapi tidak secara boleh dipercayai: tanda Δ berubah dengan draw r bagi seed 29 dan 43. Satu-satunya keadaan yang kelihatan konsisten ialah seed 17 (6/6), iaitu sifat code/guru seed itu yang belum dikenal pasti, bukan syarat yang boleh dinyatakan atau diramal terlebih dahulu. Perselisihan seed = **struktur dalam code distill** (ditentukan oleh guru + r + kunci distill), bukan hingar pengoptimuman. Bagi sebarang ujian yang mendakwa kesan kecil (< .05), ia berfungsi sebagai hingar.
- **Hipotesis pesaing terkecil (H_refit):** `A_S = g(kualiti asas code)`, dengan kualiti asas ≈ penjajaran sense dalam code yang di-distill. Latihan IB menambah kira-kira keupayaannya sendiri dari kosong, tetapi tidak melebihi max(A_T, A_0) dengan margin secara purata. Bukti yang akan mengubah kesimpulan: kesan seed 17 berulang pada seed B2 baharu (contohnya 5 seed guru baharu, 2 draw r setiap satu) dengan min Δ ≥ .03 dan CI90 di atas 0.

## 3. Bacaan keseluruhan program (P10–P14)

**Yang kini terbukti** (rujukan klasik CPU, R3 sintetik, 3 seed):
1. [Ukur] IB hujung ke hujung gagal R3 (.62–.66 vs ambang .747; P10), dan pengoptimuman sahaja (warm start, P11) tidak menyelamatkannya.
2. [Ukur] Dengan code Ising6 yang di-distill daripada guru klasik B2 bebas label, selector Ising mencapai .78–.86 (P12), iaitu ≈ guru.
3. [Ukur] Kualiti pelajar ditentukan oleh code yang diwarisi (P13: κ ≤ .006; P14: pertukaran seed pengoptimuman ≤ .05, draw r mengubah tanda Δ). Latihan IB tidak menguatkan guru separa secara boleh dipercayai (P13, P14); pada guru peluang ia berada di bawah IB dari kosong (P13: −.08).
4. [Ukur] Metrik makro bimodal: satu center ≈ .045–.05, jadi kesan < .05 memerlukan banyak draw bebas.
- Dakwaan yang dibenarkan: "selector Ising dengan code yang di-distill daripada guru klasik bebas label boleh **mewakili dan membaca** pemisahan sense guru." Tidak dibenarkan: "model Ising mempelajari sense" atau "latihan Ising menambah nilai melebihi guru".

**Cadangan:** **(c) hentikan baris ujian H_add/penguatan IB** (P13 dan P14 sudah memberi jawapan negatif secara purata; ujian lanjut hanya akan mengejar kesan seed 17 yang post hoc). Jika program mahu meneruskan Ising, **(a) R4 pseudoword sebagai ujian pemindahan guru** ialah langkah murah dan bermaklumat, dengan kawalan wajib critic P12/P13: IB2d0 sebagai arm penentu; kawalan M0/R0; laporan guru; ukuran utama A_S/A_T atau Δ dengan aturan gaya H_copy (A_S ≥ A_T − .03 dan M0 gagal); IB2 dari kosong sebagai baseline; kiraan center dan pertindihan; ≥ 2 draw bebas jika ada tombol rawak; tag `trained_with_classical_teacher=true`. **(b) laluan lain ke pembelajaran asli Ising** (contohnya pembelajaran berasaskan sampler/PCD atau objektif yang lain) ialah soalan penyelidikan baharu yang tidak dibatasi, tanpa bukti semasa yang menyokongnya; ia memerlukan pradaftar sendiri, bukan pindaan.

**Implikasi THRML/hardware:**
- (a) Bahagian Ising hanya **inferens/readout** dengan code yang dilatih secara klasik. Terjemahan THRML program tetap ini boleh dilaksanakan (selector + blok leaf 6 spin, enumerasi tepat kecil sebagai fixture), tetapi ia mesti ditanda sebagai dilatih dengan guru klasik; ia bukan bukti pembelajaran pada hardware.
- (b) Paling relevan dengan hardware (pembelajaran berasaskan sampler ialah apa yang chip boleh lakukan), tetapi tiada bukti ia berfungsi di sini; risiko tinggi.
- (c) Tiada dakwaan pembelajaran Ising; laluan THRML kekal hanya sebagai demonstrasi inferens.
- Tiada keputusan hardware atau THRML dalam P10–P14; semuanya klasik CPU.

## Lean 4

- **Fail:** `theory/IsingBP14Critic.lean` (sha256 `331fab69…8936`). Lean 4.36.0, Mathlib pinned projek. Vektor sebagai `Fin n → ℝ` dengan hasil darab titik, kerana import `InnerProductSpace` tidak dibina dalam cache Mathlib tempatan.
- **Kenyataan:**
  - Q1a `rot_norm_sq`: jika `∑ u² = 1`, `∑ r² = 1`, `∑ u r = 0`, maka `∑ (c(cos θ u + sin θ r))² = c²`. Q1b `rot_inner_u`: `∑ (c(cos θ u + sin θ r)) u = c cos θ`. Q1c `rot_midpoint`: `((m+d)+(m−d))/2 = m`.
  - Q2 `flip_bound`: jika `a = b` di luar `F ⊆ S` dan `|a − b| ≤ δ` pada `F`, maka `|∑_S a − ∑_S b| ≤ δ|F|`. `flips_needed`: `.015·90 ≤ k/2 → k ≥ 3`.
  - Q3 `pooled_eq_mean_of_seed_means` (grid 3 × 3) dan contoh berangka +.0153 < .03. Contoh bukan vakum bagi Q1 (`u = (1,0)`, `r = (0,1)`).
- **Arahan:** `lake env lean IsingBP14Critic.lean` dalam `theory/` → exit 0, tiada diagnostik, tiada `sorry`. Probe (`p14critic\probe14.lean`, salinan + `#print axioms`) → exit 0; keenam-enam teorem: `[propext, Classical.choice, Quot.sound]`. Tiada `sorryAx`.
- **Skop:** identiti aljabar dan aritmetik aturan keputusan sahaja. Lean tidak meliputi distill, latihan IB, AUC sampel terhingga, geometri ruang emisi atau hardware.

## Fail scratch dan run
`C:\Users\MUHAMA~1\AppData\Local\Temp\claude\f923afe8f7ff3cb5\e10ef8fd-21f3-4ebc-8f76-b0d511baf489\scratchpad\p14critic\`: `p14_lib.py`, `p14_diag.py` (+ `.json`, `.log`), `p14_rdraws.py` (+), `p14_swap.py` (+), `p14_stats.py` (+ `.json`), `probe14.lean`, `lean_check.log`, `log_p14_critic.py`; dilog sebagai artifact run MLflow `ising-b-r3-p14-critic`.

## Satu tindakan seterusnya (terhad)
**Revise the explanation:** tambah pindaan bertulis pada bahagian Pindaan 14 dalam ISING_B_RESULTS.md: verdict beku `ib_tracks_teacher` kekal; perselisihan seed ialah kepekaan code distill terhadap draw r (draw r segar menukar tanda Δ bagi seed 29 dan 43; seed pengoptimuman hampir tidak memberi kesan), bukan r adversarial atau hingar pengoptimuman; min Δ atas 18 titik r segar +.008; H_add tidak disokong dan baris ujian penguatan IB ditutup. Pembetulan "20" → "10" center. Keputusan R4 (pemindahan guru) atau laluan lain diserahkan kepada pengguna.

## Ringkasan bahasa mudah
Kami memutar "guru" klasik supaya separuh pandai, kemudian melihat sama ada model Ising boleh menjadi lebih pandai daripadanya. Secara purata, tidak. Model Ising tidak menyalin jawapan guru secara langsung; ia hanya mewarisi "perbendaharaan kata" (code) guru dan belajar semula. Kadang-kadang ia lebih baik daripada guru, kadang-kadang lebih teruk, bergantung pada arah rawak yang digunakan untuk merosakkan guru. Apabila kami mengulang dengan arah rawak lain, seed yang "gagal" boleh berjaya dan seed yang "berjaya" boleh gagal. Jadi perselisihan antara seed ialah nasib arah rawak, bukan tanda bahawa model Ising mempunyai kebolehan tersembunyi. Kesimpulan: model Ising boleh membawa pengetahuan guru klasik, tetapi tidak mempelajari sense dengan sendirinya pada tugas ini.
