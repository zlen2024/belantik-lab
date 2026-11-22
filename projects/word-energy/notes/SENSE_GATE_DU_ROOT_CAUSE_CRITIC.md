# Kritik bebas: arm Du (Pindaan 7) dan punca akar kehilangan kebergantungan konteks

22 November 2026. Critic bebas (Claude Opus 5.5), mengikut checkpoint critic dalam AGENT.md. Pemicu: peraturan beku Pindaan 7 memberi verdict **ambiguous** (`cd0730d5504c42969a63c7c2ffe186fe`). Pengguna juga meminta kajian punca akar: mengapa latihan membuang kebergantungan konteks, dengan Lean 4 jika boleh dan berpandukan literatur.

**Objek yang disemak:**
- [SENSE_MECHANISM_GATE_PROTOCOL.md](SENSE_MECHANISM_GATE_PROTOCOL.md), Pindaan 6 dan 7; [SENSE_GATE_STAGE2_CRITIC.md](SENSE_GATE_STAGE2_CRITIC.md); [LITERATURE_POLYSEMY_AND_TYING.md](LITERATURE_POLYSEMY_AND_TYING.md).
- Branch `sense-mechanism-gate`, HEAD `a603465` (dirty tree: hanya fail untracked/AGENT.md yang tidak menyentuh kod Stage 2).
- MLflow `word-energy-sense-mechanism-gate`:
  - Du: seed17 `0a2f4511856b4dfc9822a020f9bab9b3`, seed29 `4e3faf7b5aa8403d9d1597ff7609950c`, seed43 `f6e12f8d37294265bfcdcfde0c89daf2`;
  - V1u: `834fd3cf0916414ebcd16ab74ffcfbe7`, `f5eada1f433f4cbeada8eee111ba1b6f`, `ae2919f28c7d4c1fb15149a84a170644`;
  - rujukan D, C, V1 (Stage 2) dan data `3ee7af80e7734913a622d451a349a6c0`.
- Kod: `word_energy/star_posterior.py` (`UntiedStarPosterior`), `word_energy/sense_gate_training.py` (`make_functions(..., untied=True)`), `scripts/train_sense_gate_stage2.py`, `scripts/run_sense_gate_stage2_untied.py`.

**Batasan semakan:**
- Tiada latihan semula arm beku. Tiada kod beku atau protokol diubah. Checkpoint hanya dibaca.
- SemCor dan artikel holdout tidak disentuh. Hanya window TRAIN (200k) dan GATE (20k) daripada artikel fit dibaca.
- Satu fixture sintetik kecil (tiada data projek) dioptimumkan dengan L-BFGS.
- Semuanya simulasi CPU klasik dengan enumerasi tepat 64 state. Tiada THRML, Torx atau hardware.
- Skrip scratch: `C:\Users\MUHAMA~1\AppData\Local\Temp\claude\f923afe8f7ff3cb5\e10ef8fd-21f3-4ebc-8f76-b0d511baf489\scratchpad\s3critic\` — `runs.py`, `diag.py`, `diag2.py`, `fixture.py`, `table.py` dan output JSON/TXT; dilampirkan pada run MLflow critic.

**Label:** **[Ukur]** dikira atau diperiksa sendiri; **[Lean]** kernel-checked di bawah hipotesis yang dinyatakan; **[Inferens]** tafsiran.

## Penjelasan ringkas (bahasa mudah)

1. Model diminta meneka perkataan tengah daripada perkataan sekeliling. Ia diberi "petunjuk kekerapan" tetap yang sengaja dilemahkan (hanya ¼ daripada kekuatan sebenar).
2. Kami dapati model menggunakan hampir semua saluran konteksnya untuk menebus petunjuk kekerapan yang lemah itu, iaitu untuk belajar "perkataan mana yang biasa", bukan "apa maksud perkataan dalam ayat ini".
3. Daripada 1.15 nats yang model peroleh melalui saluran konteks, kira-kira 1.10 nats (96%) boleh diperoleh dengan medan konteks *purata* yang sama untuk setiap ayat. Hanya ≈0.04 nats datang daripada maklumat khusus ayat.
4. Model vector yang setara memperoleh ≈0.70 nats daripada maklumat khusus ayat. Jadi maklumat konteks memang ada dalam data, tetapi model Ising star ini hampir tidak dapat menggunakannya.
5. Nilai rujukan "sebelum latihan" (S_init ≈ .15) ialah gerakan rawak oleh parameter rawak, bukan kepekaan konteks yang berguna. Sebab itu latihan "menurunkan" S: ia membuang hingar, bukan membuang kefahaman.
6. Kekuatan konteks λ turun kerana ia ditentukur ke nilai optimum bagi tugas kekerapan itu. Ia bukan saluran yang dimatikan.
7. Bukti Lean menunjukkan bila satu "sense tunggal" adalah optimum secara matematik. Data menunjukkan syarat itu tidak berlaku di sini, jadi itu **bukan** penjelasannya.
8. Langkah seterusnya: satu ujian dengan petunjuk kekerapan pada kekuatan penuh, supaya saluran konteks tidak lagi perlu menanggung kekerapan.

## Ringkasan keputusan

1. **Pengukuran sah; verdict "ambiguous" betul mengikut peraturan beku** [Ukur]. Parity, salinan init dan `S_init` disemak (§1). Tiada bug.
2. **Punca akar utama: saluran konteks dirampas oleh pembetulan kekerapan (frequency hijack)** [Ukur]. Prior tetap `0.25·log(count+1)` memerlukan pembetulan bias ≈0.75·log count per perkataan. Satu-satunya jalan untuk bias per perkataan ialah interaksi center code dengan medan konteks. Medan purata (sama untuk semua window) menghasilkan bias dengan slope .68–.76 atas log count (Pearson .88–.92). Slope logit berkesan ≈ .93–1.01, iaitu unigram MLE.
3. **Maklumat khusus window yang dipakai oleh Du hampir sifar** [Ukur]. Gain window-specific ialah .041/.042/.049 nats. Bandingan: V1u .68–.71, V1 .50–.51. Loss Du (5.801–5.816) hanya .011–.026 nats lebih baik daripada model unigram ideal (5.827). D (6.32) **lebih buruk** daripada unigram, dengan gain window-specific negatif (−.051).
4. **`S_init` ialah hingar, jadi syarat "S > S_init" tidak bermaklumat** [Ukur]. Pada init, gain window-specific ialah −.004 dan loss naik secara monoton dengan λ. Gerakan posterior pada init tidak membantu ramalan.
5. **λ berada pada optimum 1D yang ditentukur** [Ukur]. Imbasan λ: minimum pada multiplier 1.0 dalam ketiga-tiga seed; |dL/dλ| ≤ .015. Ini bukan posterior collapse ke λ=0: λ=0 memberi loss 6.957.
6. **Calon (a) dominant-state ditolak sebagai mekanisme operatif** [Lean + Ukur]. Teorem kernel-checked: point mass optimum bagi objective numerator **jika dan hanya jika** setiap state mempunyai purata nisbah mesej ≤ 1. Tetapi dalam data, dominasi penuh berlaku dalam 0% target, dan state teratas yang dipelajari tidak pernah (0%) state point-mass terbaik bagi numerator. Kedudukan center code ditentukan oleh penyebut softmax (persaingan antara perkataan dan kekerapan), bukan oleh numerator.
7. **Tindakan seterusnya (satu):** pra-daftar arm Du-f. Ia sama dengan Du kecuali prior ialah `1.0·log(count+1)` (tiada parameter baharu). Laporan wajib: penguraian gain dan null konteks dikocok. Butiran dalam §6.

## 1. Kritik eksperimen: semakan pengukuran

| Semakan | Keputusan | Bukti |
|---|---|---|
| Fakta ringkasan | **Disahkan** [Ukur] | `S_native` .0644/.0999/.0885; `S_init` .1558/.1515/.1495; `S_above_init` false ×3; `S_uniform_center` .228/.242/.211; λ 3.685/3.826/3.545; G1 .159/.174/.121 (gagal); G3 ≤ 3e-17; median .0885 > .05 dan 0/3 lulus → ambiguous. |
| Salinan init Du = D | **Disahkan** [Ukur] | Loss awal Du sama tepat dengan D bagi setiap seed (contoh: seed17 6.984469131397926 kedua-duanya). `cue_*` disalin daripada `biases/internal` sebelum preflight. |
| Parity posterior JAX ↔ `UntiedStarPosterior` | **Disahkan** [Ukur] | ≤2.2e-16 (preflight). Autodiff berbanding finite difference sepadan hingga ≈1e-9 relatif. |
| Pengiraan `S_init` | **Betul secara teknik** [Ukur] | Dikira oleh `ising_gates` pada update 0 dengan window GATE, target dan seed yang sama. Pengiraan semula bebas `S_native` sepadan tepat (.06439, .09996, .08848). |
| Kesahan `S_init` sebagai rujukan | **Kelemahan reka bentuk** [Ukur + Inferens] | Init: gain window-specific −.004; dL/dλ > 0; 99.8% varians medan ialah komponen antara-window, tetapi tiada nilai ramalan. `S_init` mengukur hingar parameter rawak. Syarat beku "S > S_init" menuntut lebih hingar, bukan lebih isyarat. |
| Baseline | **Tiada baseline unigram** [Ukur] | Unigram ideal atas TRAIN = 5.827 nats. Prior-sahaja = 6.957. Du ≈ unigram + .01–.03; D > unigram. Perbandingan Du dengan D (Pindaan 7) menyembunyikan fakta ini. |

**Kesimpulan eksperimen [Inferens]:** keputusan ambigu bukan artifak pengukuran. Tetapi rujukan `S_init` dan ketiadaan baseline unigram menjadikan kedua-dua syarat G2 dan "S > S_init" kurang bermaklumat. Kecacatan sebenar ialah model hampir tidak memakai maklumat konteks; ia bukan soal nilai S tertentu.

## 2. Fakta yang diukur (TRAIN 200k window kecuali dinyatakan)

### 2.1 Penguraian loss O1 tepat

`L_g0` = g=0 (= prior sahaja, kerana Σq=1). `L_meanfield` = medan setiap window diganti dengan purata medan atas semua window TRAIN (model bebas konteks, tetapi memakai code yang dipelajari). Gain bias = `L_g0 − L_meanfield`; gain window-specific = `L_meanfield − L_native`.

| Model | `L_native` | `L_meanfield` | Gain jumlah | Gain bias | Gain window-specific |
|---|---:|---:|---:|---:|---:|
| Du17 / 29 / 43 | 5.810 / 5.816 / 5.801 | 5.851 / 5.858 / 5.850 | 1.147 / 1.141 / 1.157 | 1.106 / 1.099 / 1.107 | **.041 / .042 / .049** |
| D17 | 6.323 | 6.271 | .634 | .686 | **−.051** |
| init17 (Du=D) | 6.961 | 6.958 | −.004 | −.0004 | −.004 |
| V1u 17 / 29 / 43 | 5.194 / 5.200 / 5.205 | 5.903 / 5.895 / 5.880 | 1.764 / 1.757 / 1.753 | 1.054 / 1.063 / 1.077 | **.709 / .694 / .675** |
| V1 17 / 29 / 43 | 5.365 / 5.366 / 5.368 | 5.880 / 5.873 / 5.865 | 1.59 | 1.08–1.09 | .514 / .507 / .496 |
| Rujukan | unigram ideal 5.827; prior-sahaja 6.957 | | | | |

- Kedua-dua keluarga (Ising dan vector) memakai ≈1.05–1.1 nats untuk bias kekerapan. Perbezaannya hampir semua pada gain window-specific: Du .04 berbanding V1u .70.
- Center code seragam memberi loss 6.957 tepat (= prior-sahaja). Jadi semua maklumat, termasuk bias kekerapan, mengalir melalui center code.

### 2.2 Pengekodan kekerapan oleh medan purata

Bias bebas konteks `b_w = log Σ_s q_w^ctr(s) exp(f̄(s))`:

| Model | Slope `b_w` atas log(count+1) | Pearson | Slope logit berkesan (prior + b) |
|---|---:|---:|---:|
| Du 17/29/43 | .763/.760/.678 | .898/.883/.921 | 1.013/1.010/.928 |
| D 17/29/43 | .698/.688/.716 | .82/.81/.80 | .95/.94/.97 |
| C 17/29/43 | .91/.90/.94 | .81 | 1.16/1.15/1.19 |
| V1u (vector) | .85/.84/.81 | .84 | – |
| init17 | .0001 | .03 | .25 |

- [Ukur] Selepas latihan, setiap arm membina semula unigram (slope berkesan ≈1) melalui saluran konteks.
- [Ukur] Fixture tepat (`fixture.py`; 6 perkataan, d=2, k=2, cue **bebas** daripada center, jadi maklumat konteks sifar):
  - Dengan prior `0.25·log p`: optimum memilih λ = 6.62, dan loss mencapai H(p) (lebihan 8e-8 nats). g=0 memberi lebihan .145.
  - Dengan prior `log p`: loss g=0 sudah = H(p), dan code menjadi seragam (entropy ≈ log 4), jadi λ tidak dikenal pasti.
  - Jadi λ > 0 dan code tidak seragam boleh timbul **tanpa sebarang maklumat konteks**, semata-mata kerana prior dilemahkan.

### 2.3 λ, code dan medan (median atas 80 target G2 kecuali dinyatakan)

| Kuantiti | Du17 | Du29 | Du43 | D17 | init17 |
|---|---:|---:|---:|---:|---:|
| λ | 3.685 | 3.826 | 3.545 | 6.000 | 5.5 |
| Multiplier λ terbaik dalam imbasan {0,…,2} | 1.0 | 1.0 | 1.0 | 1.25 | 0 |
| dL/dλ (nats per unit λ) | +.002 | +.005 | −.015 | −.020 (pada had) | +.0013 |
| Entropy `q^ctr` target / bukan-stop | 1.02 / .017 | 1.29 / .021 | 1.30 / .013 | .55 / .82 | 3.72 / 3.74 |
| Jurang teratas `q^ctr` bukan-stop (2λ) | 6.65 (7.37) | 6.43 (7.65) | 7.03 (7.09) | 2.33 (12) | .22 |
| Entropy `q^cue` pada kejadian cue | .090 | .114 | .088 | .73 | 3.72 |
| Osc medan per window (pecahan 2λ) | 5.78 (.78) | 5.80 (.76) | 5.44 (.77) | 6.91 (.58) | 1.16 (.11) |
| Bahagian varians medan (berpusat) yang berubah antara window | .113 | .132 | .075 | .352 | .998 |
| `S` GATE: medan native / medan tanpa komponen purata | .064/.056 | .100/.096 | .088/.087 | .036/.133 | .156/.156 |

**Bacaan [Ukur]:**
- Dalam Du, cue code menjadi hampir deterministik (entropy ≈.1). Jadi λ ialah skala langsung medan, dan 87–92% varians medan ialah komponen purata yang sama bagi semua window, iaitu medan kekerapan.
- Center code bukan-stop menjadi point mass dengan jurang hampir 2λ. Inilah sebab G1 gagal (.12–.17): bound kes terburuk tidak lagi boleh mengalihkannya.
- Bagi target G2 (perkataan paling kerap), code lebih luas (entropy 1.0–1.3), tetapi posterior MAP tidak beralih dalam median window (kadar flip median 0; q90 .60–.97).
- Dalam D, komponen purata medan **menekan** S: state teratas 49–75% target sama dengan argmax medan purata, dan membuang komponen purata menaikkan S ke .085–.133. Dalam Du tidak begitu (0% sejajar; S hampir tidak berubah). Jadi penekanan S dalam Du tidak datang daripada penjajaran dengan medan purata. Ia datang daripada isyarat window-specific yang kecil.

### 2.4 Kriteria optimum point mass per target (TRAIN, 80 target)

Untuk target t dengan window positif `P_t` dan `M_j(s) = exp f_j(s)`:

| Kriteria | Du17 | Du29 | Du43 | D17 | init17 |
|---|---:|---:|---:|---:|---:|
| Dominasi penuh (`f_j(s*) ≥ f_j(s)` ∀ j,s; hipotesis teorem A) | 0 | 0 | 0 | 0 | 0 |
| Numerator: point mass pada state terbaik optimum global (max purata nisbah ≤ 1; teorem B+C) | .79 | .41 | .69 | .91 | .03 |
| State teratas dipelajari = state point-mass terbaik numerator | 0 | 0 | 0 | .73 | .01 |
| O1 penuh: point mass pada state teratas dipelajari pegun peringkat pertama | 0 | 0 | .01 | 0 | 0 |
| Kelebihan medan ke atas state teratas (median of median, nats) | 3.09 | 3.22 | 3.23 | 0 | .60 |

**Bacaan [Ukur]:**
- Syarat dominasi (calon a) tidak pernah berlaku.
- Dalam Du, center code tidak diletakkan di mana numerator (kebolehjangkaan window sendiri) mahukannya. Ia diletakkan oleh penyebut O1, iaitu persaingan dengan 1,999 perkataan lain dan pembetulan kekerapan.
- Point mass pada state teratas tidak pegun bagi O1 penuh. Ini konsisten dengan target yang mengekalkan entropy ≈1. Jadi hipotesis "point mass ialah optimum, maka posterior tidak bergerak" tidak menerangkan Du.

## 3. Punca akar: calon (a)–(d)

| Calon | Status | Bukti |
|---|---|---|
| (a) Dominant state / most-frequent-sense: point mass optimum kerana medan menyokong state yang sama dalam semua window | **Ditolak sebagai mekanisme Du** [Lean + Ukur] | Teorem A/B/C kernel-checked, tetapi hipotesisnya gagal dalam data (dominasi 0%; state dipelajari ≠ optimum numerator 100%). Ia masih menerangkan sebahagian kes C/D (Stage 2 critic) sebagai kes khas. |
| (b) Posterior-collapse analogue: λ dikecilkan kerana konteks tidak berbaloi | **Diperhalusi, tidak dalam bentuk asal** [Ukur] | λ tidak runtuh ke 0. Ia berada pada optimum 1D yang ditentukur (minimum pada multiplier 1.0). Persamaannya dengan Bowman 2016 ialah ini: saluran laten/konteks dipakai untuk sesuatu yang **bebas konteks**, iaitu bias kekerapan (96% gain). Pada init dL/dλ > 0 kerana medan rawak ialah hingar. Ini selari dengan kejatuhan awal λ dalam Du, tetapi trajektori sebelum update 1000 tidak direkod, jadi sebab D naik ke had manakala Du turun ialah [Inferens]. |
| (c) Cue code tidak membezakan sense pada teks semula jadi | **Disokong, dengan pembetulan** [Ukur] | Gain window-specific Du .04 berbanding V1u .70 pada data yang sama. Maklumat konteks wujud, tetapi medan Ising6 star (6 dimensi, cue hampir ±1, satu arah purata menanggung kekerapan) hanya membawa sedikit. |
| (d) Tiada pemboleh ubah sense eksplisit / mekanisme penugasan | **Tidak diuji secara langsung** [Inferens] | Dengan gain window-specific .04 nats, tiada isyarat yang cukup untuk memecahkan mana-mana mod. Mekanisme penugasan (MSSG/AdaGram/Word2GM) tidak dapat membantu jika saluran konteks sudah dirampas. Ini isu kedua selepas frequency hijack. |

**Rantai sebab yang paling disokong [Ukur → Inferens]:**
1. Prior tetap dilemahkan (×0.25), jadi ≈1.1 nats loss boleh diperoleh dengan membina semula unigram.
2. Dalam Ising star, bias per perkataan hanya boleh datang melalui `log Σ_s q_w(s) e^{f(s)}`. Jadi medan konteks membina komponen purata yang besar (87–92% varians), center code bukan-stop menjadi point mass mengikut kekerapan, dan λ ditentukur untuk julat bias itu (≈3.5–3.8 dalam Du).
3. Kapasiti medan yang tinggal untuk maklumat khusus window kecil (.04 nats). Posterior target hampir tidak bergerak (S .06–.10).
4. `S_init` yang tinggi ialah hingar parameter rawak. Latihan membuang hingar itu, jadi S "turun di bawah init".

**Hipotesis bersaing yang belum diasingkan:** (F) frequency hijack lawan (B) bottleneck perwakilan Ising6 star (6 spin, center code berkongsi 64 state bagi 2,000 perkataan). Kedua-duanya meramal gain window-specific rendah dalam Du. F meramal gain itu naik apabila prior diberi skala penuh; B meramal ia kekal rendah.

## 4. Status Lean 4

**Claim (numerator, satu target, parameter lain beku):** ι terhingga (state), J terhingga (window), `M j s > 0`, q dalam simpleks, `F q = Σ_j log Σ_s q(s) M_j(s)`.

Fail: `projects/word-energy/theory/SenseGateRootCause.lean`, namespace `WordEnergy.SenseGateRootCause` (sha256 `bdb72e8a488f1742ea046641dd8f66beba8e6c5dc642f69bbafb5ca2d0be0e6e`).

| Teorem | Pernyataan |
|---|---|
| `pointmass_optimal_of_dominant` (A) | Jika `M j s ≤ M j s0` ∀ j,s, maka `F q ≤ Σ_j log M_j(s0)`. Kesamaan pada point mass (`F_pointmass`). |
| `pointmass_strict_of_dominant` (A′) | Di bawah dominasi, jika `q s1 > 0` dan `M j0 s1 < M j0 s0` bagi suatu j0, maka ketaksamaan adalah ketat. |
| `crossing_needed` (A″, jenis converse) | Jika q sekurang-kurangnya sebaik point mass pada s0 dan menyimpan jisim pada s1 yang kalah ketat dalam suatu window, maka wujud window yang meletakkan suatu state ketat di atas s0. |
| `pointmass_optimal_of_ratio` (B) | Jika `Σ_j M_j(s)/M_j(s0) ≤ |J|` ∀ s, maka point mass pada s0 ialah maksimum global F. |
| `mixture_improves` (C) | Jika `Σ_j M_j(s1)/M_j(s0) > |J|`, wujud ε ∈ (0,1) dengan `Σ_j log M_j(s0) < Σ_j log((1−ε)M_j(s0) + εM_j(s1))`. |
| `pointmass_global_max_iff` (B+C) | Point mass pada s0 memaksimumkan F atas simpleks **iff** ∀ s, `Σ_j M_j(s)/M_j(s0) ≤ |J|`. |

**Arahan dan keputusan:**
- Root `projects/word-energy/theory`; Lean 4.36.0 (commit `611c117`), Lake 5.0.0, Mathlib `fc4f59e5` (pin sedia ada).
- Diimport melalui `WordEnergy.Boltzmann`, kerana `import Mathlib` penuh tidak dicache.
- `lake env lean SenseGateRootCause.lean` → **EXIT 0**: tiada error dan tiada `sorry` (grep = 0). Hanya ada amaran linter: `push_neg` deprecated dan section variable tidak dipakai.
- Probe aksiom (salinan + `#print axioms` bagi enam teorem utama) → EXIT 0. Semua teorem bergantung hanya pada `propext, Classical.choice, Quot.sound`.

**Apa yang bukti ini TIDAK tetapkan:**
- Ia hanya tentang **numerator**. Penyebut softmax O1 (`−Σ_j log(B_j + e^{π_t}⟨q,M_j⟩)`) tidak termasuk. Objective penuh tidak concave dalam q.
- Ia tentang q bebas dalam simpleks, bukan keluarga Ising6 21 parameter. Ia juga menganggap parameter lain (cue, g) beku.
- Ia tidak membuktikan dinamik latihan, kelakuan Adam, data, atau bahawa NumPy mengira M dengan betul.
- Secara empirik, hipotesis A tidak pernah dipenuhi dan kriteria B tidak menentukan code yang dipelajari (§2.4). Jadi peranan Lean di sini ialah **menolak** calon (a) dengan tepat: ia menetapkan syarat yang perlu dan cukup, dan data menunjukkan syarat itu bukan yang mengikat.

## 5. Kritik hipotesis

**Ramalan yang gagal:** "Ising star posterior dengan objective ramalan center menghasilkan anjakan sense bergantung konteks pada teks semula jadi." Dengan code dipisahkan (Du), `S` kekal .06–.10, di bawah `S_init`, dan G1 gagal.

**Menyangkal atau tidak menguji?** [Inferens]
- **Tidak menyangkal** mekanisme star secara umum. Dalam reka bentuk Stage 2, objective ramalan center dengan prior dilemahkan menyalurkan ≈96% gain konteks kepada kekerapan. Hipotesis "konteks menganjakkan sense" belum diuji dalam keadaan di mana saluran konteks bebas daripada tugas kekerapan.
- **Menyangkal** versi operasi seperti yang dibekukan: Ising6 star, prior ×0.25, O1, 6000 update. Versi ini memberi kebergantungan konteks yang hampir sifar dari segi maklumat (.04 nats), walaupun saluran λ aktif.
- Hipotesis R (role-tying) **sebahagiannya disokong**: pemisahan menurunkan loss (6.34 → 5.81) dan menaikkan S (.02–.05 → .06–.10). Tetapi hampir semua penurunan loss itu ialah bias kekerapan yang lebih baik (gain bias .69 → 1.10), bukan konteks.

**Bukti yang akan mengubah kesimpulan:**
- Du-f (prior skala penuh) menunjukkan gain window-specific ≥ .2 nats dan `S` melebihi null konteks dikocok → F disokong, dan mekanisme star masih layak diuji.
- Gain window-specific kekal ≤ .1 nats → B disokong. Tolak Ising6 star dengan ramalan center bagi teks semula jadi, dan beralih kepada pemboleh ubah sense eksplisit (K komponen dengan penugasan, seperti MSSG/AdaGram/Word2GM) atau d yang lebih besar, sebagai objective baharu yang dipra-daftar.

**Hipotesis bersaing terkecil — F (frequency hijack):** pengecutan kebergantungan konteks berpunca daripada prior tetap yang dilemahkan. Saluran center-code × medan konteks terpaksa membina semula unigram. Ini analogi Bowman 2016 (laten dipakai untuk sesuatu yang decoder/prior sepatutnya tanggung) dan relevan dengan McCarthy 2004 (kekerapan ialah penyelesaian yang kuat). Literatur hanya disahkan pada peringkat abstrak.

## 6. Tindakan seterusnya (satu, terhad): tambah kawalan yang dinyatakan — arm Du-f

Memerlukan keputusan pengguna dan pindaan protokol bertarikh yang dibekukan sebelum kod ditulis. SemCor kekal tertutup.

- **Satu-satunya perubahan:** prior = `1.0·log(count+1)` (unigram MLE atas pool; tiada parameter baharu), bukan `0.25·log(count+1)`. Semua yang lain sama dengan Du: data `3ee7af80…`, seed 17/29/43, 6000 update, batch 128, Adam .01, clip 5, λ_max 6, λ awal 5.5, O1 tepat, init yang sama, dan G1/G2/G3 pada 80 target yang sama.
- **Laporan wajib** (skrip `diag.py`/`diag2.py` boleh dijadikan kod beku):
  - baseline unigram ideal (5.827) dan prior-sahaja;
  - penguraian gain bias berbanding gain window-specific;
  - `S` dengan null **konteks dikocok** (cue dipadankan semula secara rawak antara window GATE, kawalan jenis Dubossarsky 2018), menggantikan `S_init` sebagai rujukan;
  - V1u dengan prior yang sama sebagai matched vector.
- **Tafsiran beku yang dicadangkan:**
  - gain window-specific Du-f ≥ .2 nats **dan** `S_native` ≥ 2× S null kocok dalam ≥2/3 seed → F disokong;
  - gain ≤ .1 nats → B disokong; tolak arm star ini bagi teks semula jadi;
  - selainnya ambigu.
- **Had:** prior penuh mengubah keseimbangan O1, jadi λ dan code boleh berubah secara kualitatif (fixture: dengan prior tepat dan tiada maklumat konteks, λ tidak dikenal pasti). Ambang .2/.1 ialah cadangan critic dan perlu dipersetujui pengguna. Tiada THRML atau hardware.

Iterasi ini tidak boleh menukar ambang Pindaan 6/7 secara retroaktif. Verdict Pindaan 7 kekal **ambiguous**.
