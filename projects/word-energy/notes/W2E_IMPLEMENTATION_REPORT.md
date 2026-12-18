# Laporan implementasi Word2Energy (8 Disember 2026)

Pelaksana: Claude Sonnet 5.5. Spec: `ASTRA_WORD2ENERGY_ARCH_PLAN.md` (tidak diubah) dan pradaftar `W2E_PREREG_PHASE_AB.md` (dibekukan sebelum latihan). Branch `sense-mechanism-gate`, HEAD `e31a9e2`, tree dirty (kerja ini belum dikomit; tiada push, HF, Modal, cloud, GPU atau cip). Tier: `classical` / `cpu_gpu_simulator`. Skor Astra 9.72 ialah kesediaan reka bentuk dan tidak menggantikan gate.

## 1. Verdict setiap fasa

| Fasa | Verdict | Ringkas |
|---|---|---|
| A. Implementasi, oracle, fixture | **LULUS** [Ukur] | 18 ujian, semua lulus; transfer exact sepadan brute force ≤2e-15; gradient autodiff sepadan beza pusat; fixture 65/64 dan 1057/1040 lawan 1060/1040 dihasilkan semula |
| B. Dev lexical (WikiText-2, 3 seed, 7 arm) | **H1 gabungan INCONCLUSIVE; komponen CE: STOP; H2: STOP** [Ukur] | lihat §3–§4 |
| Penilaian akhir | **TIDAK DIJALANKAN** | tiada split buta sah, tiada set similarity berlesen |
| A/B-2 kawalan signed | **Selesai**: kedua-dua lebih baik (§8b); gate tidak berubah |
| C. Konteks/polysemy (H3), THRML | **TIDAK LAYAK / tidak dimulakan** | H1 tidak GO; API konteks dan oracle sudah diuji dalam Fasa A |
| Lean | **LULUS (skop sempit)** [Lean] | `theory/W2ECauchySchwarz.lean`, lihat §6 |

## 2. Apa yang dibina

- `word_energy/w2e/core.py`: log-partition exact bagi graf bintang L path (pusat + m cue + calon) melalui transfer-matrix `O(K·L·2^L)` (JAX float64, autodiff); skor pasangan `S=logZ_pair−logZ_w−logZ_v`; skor konteks `S(w,v|C)=logZ(pusat,C,v)−logZ(pusat,C)−logZ_v`; jadual enumerasi 2^K bagi penilaian; oracle brute-force numpy bebas (tidak berkongsi kod transfer); `graph_summary`.
- `model.py` (7 arm), `train.py` (SGNS logit `x=γS+b+log(f_pair/ν)`, Adam, checkpoint/resume), `evaluate.py` (CE penuh-vocab, T, bootstrap), `gate.py` (peraturan §7 beku), `data.py` (split artikel baharu), `experiment.py`, `tracklog.py`, `synthetic.py`, CLI `scripts/w2e_cli.py` (`build-data`, `run-arm`, `select-lr`, `analyze`, `query`, `synth-smoke`, `bench`, `log-mlflow`).
- API konteks: `core.context_score`, `experiment.query(word, cues)` (ranking semua calon, m≥0; m=0 sepadan baris matriks skor).
- Ujian: `tests/test_w2e_core.py` (17), `tests/test_w2e_pipeline.py` (1, CLI smoke sintetik: latih, simpan, muat semula, query, nilai semula, status gate). Jalankan: `.venv/Scripts/python.exe tests/run_w2e_tests.py` (venv tiada pytest; ujian ialah fungsi `assert` biasa).

### Perkara yang diuji [Ukur]
q ternormal dan invarian anjakan tenaga; `logsumexp` stabil (h,J×400); empty context = skor pasangan; λ=0 → skor 0 (pasangan dan konteks); simetri `S(w,v)=S(v,w)` dan gauge flip spin; token berulang dan cue berulang masing-masing dengan state sendiri; identiti K=2 `S−Σlog cosh λ=log[1+tanh J_w tanh J_v tanh λ₁ tanh λ₂]`; self-pair/heterophily (Cauchy–Schwarz); bukan-aditif dua daun K=1; kiraan spin/darjah sebelum dan selepas target; product-of-marginals mengekalkan min spin dan membuang korelasi; init sifar memberi gradient J sifar tetapi init kecil tidak; resume checkpoint sama bitwise dengan larian tanpa henti (tiada langkah berganda) dan skor laluan latihan = laluan penilaian; sempadan gate tepat (U95=.02, L95=.01, ρ −.03, CI [.003,.006]) dan NaN/hilang tidak pernah beri GO/STOP.

## 3. Data (Fasa B) [Ukur]

WikiText-2 raw v1, `train.parquet` sahaja (SHA `49280f3d…`), CC-BY-SA-3.0/GFDL. Split artikel seed 52010: **450 train / 150 dev**, 0 pertindihan tajuk. Validation rasmi dikecualikan (digunakan untuk tuning terdahulu). V=2,000 (train sahaja, count≥5). **Coverage token: 74.5% train, 73.1% dev (<90% → gate coverage gagal).** 100,000 pasangan positif berarah (50k tak berarah disimetrikan); dev = 771,760 pasangan berarah merentas 150 dokumen. f_pair add-0.5; ν unigram^.75; R=5. Manifest: `experiments/w2e/data/manifest.json`. Corpus ini dipakai dalam eksperimen terdahulu maka **tiada split buta**.

## 4. Keputusan dev (CE nats/target, macro-dokumen, purata 3 seed, pada T* dipadan) [Ukur]

| Arm | Param/perkataan | lr dipilih | CE (T*) | CE (T=1) | CE − B (bootstrap) |
|---|---|---|---|---|---|
| unigram (`f_pair`) | 0 | n/a | 5.9337 | 5.9337 | n/a |
| **SGNS untied d=6 (primer)** | 12 | .01 | **5.8265** | 5.8547 | B − SGNS = **+0.0387** [L95 .0369, U95 .0405] |
| SGNS untied d=5 (sensitiviti) | 10 | .01 | 5.8332 | 5.8540 | +0.0320 [.0301, .0338] |
| SGNS tied d=11 | 11 | .003 (tepi grid) | 5.8435 | 5.8691 | +0.0217 [.0199, .0236] |
| J0 padan K=6 | 6 | .01 | 5.8617 | 5.8797 | gain −0.0035 [−.0047, −.0022] |
| shared-J | 6 (+5 global) | .03 | 5.8634 | 5.9053 | gain −0.0018 [−.0029, −.0007] |
| J0 padan parameter (K=11) | 11 | .01 | 5.8456 | 5.8839 | gain −0.0196 [−.0209, −.0183] |
| **B (J_w per perkataan)** | 11 | .03 | 5.8652 | 5.9057 | n/a |
| product-of-marginals pada B (T B tetap) | n/a | n/a | 5.8738 | n/a | gain **+0.0086** [.0082, .0090] |

Per seed (T*): B 5.8635/5.8654/5.8666; SGNS-d6 5.8270/5.8238/5.8286 (urutan sama pada ketiga-tiga seed). Selang ialah bootstrap dokumen, bersyarat pada tiga seed. Rekod ini ialah **development**; lr dipilih pada dev seed 17 dan keputusan dilapor pada dev yang sama.

### Gate
- **H1 komponen CE: STOP** (L95(CE_B − CE_SGNS)=.0369 > .02). SGNS-d6 mengatasi unigram (U95 −.1041) dan B mengatasi unigram (U95 −.0661), jadi benchmark sensitif.
- **H1 gabungan: INCONCLUSIVE**: coverage 74%<90%, set similarity berlesen tiada (tiada muat turun dibuat), Δρ tidak dikira. Kuasa CE cukup (MDE 80% = .0027 nats < .02).
- **H2: STOP**: tiga daripada empat perbandingan memberi gain negatif (J0 padan-K, shared-J, J0 padan-parameter lebih baik atau sama dengan B); intervensi product-of-marginals memberi gain +.0086 dengan L95>0 dan U95<.01: **kebergantungan pada korelasi wujud tetapi di bawah margin praktikal .01** (nota kebergantungan dicetuskan). STOP bermaksud: tiada alasan menskala J_w berdasarkan bukti leksikal ini; **bukan** pembuktian bahawa J tidak pernah berguna.

### Diagnostik anti-collapse (`diagnostics.json`) [Ukur]
B seed 17: entropi q purata 0.99 nat daripada maksimum 4.16, Hellinger berpasangan purata .95, λ=.80, γ=.66, |J| purata 1.05, kov spin bersebelahan purata .10. Tiada collapse ke landskap seragam atau sama. Loss latihan masih turun ≈.008/epoch pada epoch 8 untuk semua arm (belum tumpu) dan T*≈1.5–2 (pada T=1 semua arm terlalu yakin).

## 5. Envelope operasi [Ukur]
Latihan 100k pasangan×8 epoch: 40–70 s (sasaran ≤15 min); epoch tunggal selepas warm-up ≈4.4 s; 1,000 query full-vocab ≈1.5 s melalui transfer (sasaran ≤5 min); peak RSS ≤0.45 GiB (sasaran ≤4 GiB). Peak RSS diukur dengan Windows `GetProcessMemoryInfo`.

## 6. Lean [Lean]
`theory/W2ECauchySchwarz.lean`, `w2e_log_cauchy_schwarz`: untuk `x y : Fin n → ℝ` dengan tiga hasil darab dalam positif, `2 log⟨x,y⟩ ≤ log⟨x,x⟩ + log⟨y,y⟩`. Arahan: `cd theory && lake env lean W2ECauchySchwarz.lean` (Lean 4.36.0, Mathlib pin projek), keluaran `#print axioms`: `propext, Classical.choice, Quot.sound` (tiada `sorryAx`). Ini mengesahkan **ketaksamaan vektor nyata sahaja**; ia tidak mengesahkan pemetaan `φ_A` ke kod Python, penaksiran, atau kesan pada data. Identiti `φ_A`/`S_B` dan PSD tidak diformalkan dalam run ini [belum diuji].

## 7. Perubahan daripada pelan
- λ ialah skalar dilatih (bukan jadual) dan γ,b skalar; kuasa H1 dilaksanakan sebagai `2.487·SE ≤ .02`; jika SGNS gagal mengatasi unigram H2 INCONCLUSIVE (tambahan pelaksanaan, tidak dicetuskan); penilaian akhir dan similarity tidak dijalankan. Selebihnya mengikut pelan.
- Pilihan lr/epoch dibuat pada dev yang sama dengan pelaporan (rekod development).

## 8. Critic Opus 5.5 (`OPUS_W2E_CRITIC.md`) [Ukur/Lean/Inferens]
- [Ukur] Tiada ralat dalam `core`, `evaluate`, `gate` atau `analyze()`. CE dikira semula dengan numpy bebas (beza ≤8.9e-16); latihan semula seed 17 sama bit demi bit; tiada kebocoran bermakna (11 baris boilerplate sama, 0.22% 8-gram).
- [Ukur] Jurang B−SGNS-d6 dan STOP H2 tidak bergantung pada had 8 epoch: dengan epoch oracle (seed 17) jurang +.0357, J0K11 −.0165.
- [Inferens] Kesimpulan yang sah: **H1 INCONCLUSIVE** dan **H2 STOP** (untuk menskala J_w atas bukti pasangan ini). "H1 STOP" tidak boleh dilapor: label `H1_ce_component=STOP` ialah deskriptif kerana coverage gagal.
- [Inferens] Tafsiran: rejim data kecil (hanya 4.1% pasangan train digunakan; model kiraan pada 100k pasangan sama memberi 5.8116, lebih baik daripada semua arm); ≈.017 daripada jurang .039 ialah kos PSD/heterofili yang dikongsi dengan SGNS tied (70.9% jisim pasangan dev melanggar syarat bagi SGNS-u6; B dan tied 0%), baki ≈.022 khusus kepala B (q_w tajam, hampir kod 6-bit Hamming). Objektif pasangan secara struktur tidak boleh mengenal pasti J (witness pelan §5.B), jadi STOP H2 selaras dengan pelan, bukan penolakan umum J_w.
- [Lean] `theory/W2ECriticBounds.lean`: |S_B|≤Kλ, implikasi heterofili selepas softmax, dan dot product tied (aksiom standard, tiada `sorryAx`). Hanya pernyataan nombor nyata.
- Had critic: bahagian diagnostik 4× data (§1.7) tidak diisi dalam laporannya, jadi tiada angka 4× data dipakai di sini.
- Kecacatan terendah (tiada kesan angka): kawalan signed-bilinear dan kiraan/PPMI tiada dalam matriks; equal-compute tidak dilapor; sgns_t11 di tepi grid lr; `raw_gamma` dikira sebagai parameter SGNS.


## 8b. Fasa A/B-2: dua kawalan signed (dev sahaja) [Ukur]
Pradaftar `W2E_PREREG_PHASE_AB2.md` (dibekukan sebelum latihan; butiran beku oleh Opus 5.5 atas arahan pengguna supaya keputusan diautomasikan; mesej Opus sendiri bukan kelulusan pengguna). Protokol, data, seed, grid lr, 8 epoch dan bootstrap sama dengan A/B; arm lama kekal bitwise (B s17 CE@T* 5.8634856200561805, diuji). Ujian: 22/22 lulus (4 ujian baharu: λ bertanda lawan brute force, kernel tidak PSD membolehkan heterofili, laluan latih = laluan nilai, arm beku tidak berubah).

| Arm | CE (T*) | CE (T=1) | lr | Δ |
|---|---|---|---|---|
| B | 5.8652 | 5.9057 | .03 | n/a |
| **B_signed** (σ=+++−−−) | 5.8522 | 5.8727 | .03 | Δ2=B_signed−B = **−0.0130** [−.0144, −.0115] → lebih baik |
| SGNS tied d=11 | 5.8435 | 5.8691 | .003 | n/a |
| **sgns_sb11** (σ=+×6, −×5) | **5.7956** | 5.8123 | .003 (tepi grid) | Δ1=sb11−t11 = **−0.0479** [−.0500, −.0456] → lebih baik |
| SGNS untied d=6 | 5.8265 | 5.8547 | .01 | sb11−u6 = −0.0309; B_signed−u6 = +0.0257 [.0244, .0271] |

Kedua-dua kawalan lebih baik: menurut jadual tafsiran pradaftar, kekangan PSD/heterofili ialah komponen nyata bagi kedua-dua kepala. B_signed menutup sebahagian jurang B−u6 (.0387 → .0257) tetapi masih melebihi margin .02. Signed-bilinear tied (11 param/perkataan) mengatasi malah SGNS untied d=6 (12 param). **Kesan pada gate: tiada.** H1 kekal INCONCLUSIVE dan H2 kekal STOP (gate beku tidak diubah; comparator primer kekal sgns_u6). Hakikat bahawa comparator yang lebih kuat wujud (sb11) bermaksud jurang B−comparator terbaik lebih besar (.0566 lawan sb11); ini rekod deskriptif dan bukan verdict. Had: sb11 dipilih pada tepi grid lr, CE ini dev-tuned, satu corak σ sahaja, dan B_signed kekal K=6. MLflow: run agregat `afbd3117c1904a9184d3434135abbdf8` (tag `control_AB2`, hash pradaftar). Skrip: `experiments/w2e/run_ab2.sh`; analisis: `experiments/w2e/dev/ab2_analysis.json`.

## 9. Status disekat dan satu tindakan seterusnya
- **Disekat:** H1 gabungan (tiada set similarity berlesen, coverage <90% di bawah V≤2,000); penilaian akhir (tiada split buta); Fasa C/H3 dan THRML (syarat H1 GO tidak dipenuhi); sebarang tuntutan chip. Pindaan 51/G4-1 kekal ditahan.
- **Tindakan terhad seterusnya:** pradaftar baharu (dev sahaja) yang menambah arm signed (sb11) sebagai comparator primer pilihan dan lanjutan grid lr ke bawah, serta kiraan/PPMI dan lebih banyak pasangan train (critic: rejim data 4%); keputusan perlu pengguna kerana ia mengubah comparator primer H1 dan perlu pradaftar H1 baharu. Tiada dibuat.

## 10. Artifak
Kod/ujian/CLI di atas; data `experiments/w2e/data/`; larian `experiments/w2e/dev/<arm>_s<seed>_lr<lr>/` (`done.json`, `params.npz`, `ce_doc.npz`, `ckpt.npz`); `analysis.json`, `lr_selection.json`, `diagnostics.json`, `bench.json`; skrip `experiments/w2e/run_tuning.sh`, `run_final.sh`; MLflow lokal `sqlite:///tracking/mlflow.db`, experiment `word-energy-w2e`: **run agregat `cab0b39d64864a0090e58045a265149a`** (tag `child_runs` memetakan 42 larian arm/seed/lr; kunci idempotensi `w2e_key`); `theory/W2ECauchySchwarz.lean`; `notes/PROMPT_TERRA_W2E_CRITIC.md` (untuk Terra, jawapan: `TERRA_W2E_REVIEW.md` belum wujud).
