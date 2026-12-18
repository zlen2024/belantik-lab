# Pradaftar Word2Energy Fasa A/B (8 Disember 2026)

Dibekukan **sebelum** sebarang latihan atau penilaian pada corpus. Rujukan reka bentuk: `ASTRA_WORD2ENERGY_ARCH_PLAN.md` (tidak diubah). Pelaksana: Claude Sonnet 5.5. Skop: CPU tempatan, `execution_tier=classical`, `device_class=cpu_gpu_simulator`. Tiada Modal, extro-sim, GPU, cip, atau SemCor/holdout/GATE/PW-EVAL/`eval_*`. Tiada commit/push/HF.

## 1. Pilihan pelaksanaan yang tidak ditetapkan oleh pelan (dengan sebab)

| Perkara | Pilihan | Sebab |
|---|---|---|
| Pengekodan | spin {-1,+1}, `q_w ∝ exp(L_w)`, `U_w=-log q_w` tak berdimensi, graf path K=6 (6 medan, 5 J) | pelan §5 |
| λ | **satu skalar dilatih**, `λ=softplus(raw)`, init 0.7 (τ=tanh λ≈.60), julat (0,∞) secara struktur; tiada jadual λ per koordinat dalam smoke | pelan §5.B "satu λ dikongsi sebagai calon awal" |
| γ, b | `γ=softplus(raw)`, init 1.0; b skalar init 0 (b malar menghilang dalam softmax kosa kata, hanya berperanan dalam klasifier) | pelan §7 |
| Init | h ~ N(0,.1²), J ~ N(0,.05²), U,C SGNS ~ N(0,.1²); seed `[seed,31337,hash(arm)]` | init sifar beri gradient J sifar (diuji) |
| Pengiraan | latihan: transfer exact (`core.log_z_star`); penilaian: jadual enumerasi 2^K (diuji sama dengan transfer ≤1e-10) | kos; pelan §5.B |
| Skor konteks | `S(w,v|C)=logZ(centre,C,v)−logZ(centre,C)−logZ_v` | pelan §3 kontrak |
| Data | WikiText-2 raw v1 **train.parquet sahaja** (SHA `49280f3d…`), 600 artikel, split artikel baharu seed 52010: **450 train / 150 dev**. Validation rasmi (60 artikel) **dikecualikan** (digunakan untuk tuning terdahulu). Tiada split buta: semua artikel train pernah digunakan dalam eksperimen terdahulu, jadi **tiada penilaian akhir** dibuka. | pelan §177 "dataset lama tidak jadi ujian buta" |
| Token/tetingkap | huruf kecil `[a-z]+`, baris bebas, tetingkap ±2, span tetingkap mesti in-vocab sepenuhnya, tiada subsampling | selaras fixture terdahulu; dibekukan |
| Kosa kata | 2,000 teratas train sahaja, count≥5, seri leksikografi | V≤2,000 |
| Pasangan | 50,000 pasangan tak berarah (dengan penggantian, seed 17) → **disimetrikan ke 100,000** pasangan berarah positif; dev = **semua** pasangan berarah dev (771,760) | pelan §7 "simetrikan" |
| f_pair | marginal sasaran pasangan train, add-0.5 | sokongan positif |
| Noise ν | unigram^.75 train, dengan penggantian, R=5, accidental hit dibenarkan; draw `[seed,7919,epoch]` baharu setiap epoch (sama merentas arm) | pelan §5 |
| Logit | `x=g(w,v)+b+log(f_pair(v)/ν(v))`; kalibrasi `p_T(v|w) ∝ f_pair(v)exp(g/T)`; T dipadan pada dev (1-D bounded dalam log T∈[ln .05, ln 50]); lapor T* dan T=1 | pelan §5 |
| Optimizer | Adam, clip global-norm 5, batch 512 (ekor tidak penuh digugurkan), **8 epoch**, grid lr **{.003,.01,.03,.1}** dipilih per arm pada dev CE@T* (macro-dokumen) pada seed 17; grid sama untuk semua arm; kemudian seed 17/29/43 pada lr terpilih | "peluang tuning setara" |
| Checkpoint | simpan setiap epoch (parameter+optimizer); resume ditentukan sepenuhnya oleh seed+epoch; diuji bitwise sama dengan larian tanpa henti | tiada langkah berganda |
| MLflow | tracker lokal `sqlite:///tracking/mlflow.db` melalui `word_energy.tracking`; experiment `word-energy-w2e`; satu run per (arm,seed) + satu run agregat; kunci idempotensi tag `w2e_key` | AGENT.md |

## 2. Matriks dibekukan

Arm (K=6 melainkan dinyatakan; parameter aktif per perkataan): **B** (h6+J5=11), **J0** (J≡0, 6), **sharedJ** (J dikongsi 5 global, 6), **J0K11** (K=11, J≡0, 11 — padan parameter B), **sgns_u6** (U,C d=6 → 12; comparator primer), **sgns_u5** (10; sensitiviti), **sgns_t11** (U sahaja d=11; kawalan tying), **unigram** (`p=f_pair`), dan intervensi **product-of-marginals** pada checkpoint B (h'=artanh(E_q s_i), J'=0, λ,γ,b dan **T B** dikekalkan; T dipadan semula sebagai sensitiviti). Seed 17/29/43 untuk semua arm terlatih.

## 3. Inferens dan gate (ikut pelan §7, tidak diubah)

- CE macro-dokumen (150 dokumen dev): purata sasaran dalam dokumen → dokumen → seed (berat sama). Beza berpasangan per dokumen purata-seed; 10,000 bootstrap dokumen, kunci 20261208, had satu sisi 95% (L95=kuantil 5%, U95=kuantil 95%); sama draw merentas perbandingan. CI bersyarat pada tiga seed.
- H1: GO jika SGNS-d6 mengatasi unigram (U95<0), B mengatasi unigram (U95<0), U95(CE_B−CE_SGNS)≤.02, **dan** L95(ρ_B−ρ_SGNS)≥−.03. STOP: L95(CE_B−CE_uni)≥0, atau L95(CE_B−CE_SGNS)>.02, atau U95(Δρ)<−.03. Antara keduanya INCONCLUSIVE. Coverage minimum: 90% token sasaran in-vocab per split utama **dan** 80% item similarity. **Kuasa:** dilaksanakan sebagai `2.487×SE(beza CE B−SGNS, dokumen) ≤ .02` (kuasa .80 pada margin, satu sisi .05) — pilihan pelaksanaan saya.
- Tiada set similarity berlesen dalam repo; **tiada muat turun** dibuat (kebenaran dan terma belum disahkan). Maka Δρ tiada → **H1 gabungan INCONCLUSIVE**; komponen CE dilapor secara deskriptif. Liputan token sebenar 74.5% (train) dan 73.1% (dev) (< 90%), diketahui sewaktu membina data (sifat data, bukan keputusan model): gate coverage **gagal** di bawah V≤2,000; H1 INCONCLUSIVE walau apa pun CE.
- H2: gain=CE(comparator)−CE(B) pada empat perbandingan (J0 padan K, shared-J, J0 padan parameter, product-of-marginals). GO jika semua L95≥.01; STOP jika mana-mana U95<.01; selainnya INCONCLUSIVE. Tambahan pelaksanaan: jika SGNS-d6 tidak mengatasi unigram (benchmark tidak sensitif) H2 INCONCLUSIVE. Laporan kebergantungan korelasi jika L95>0 dan U95<.01 pada intervensi.
- Penilaian akhir: **tidak dijalankan** (tiada split buta sah, tiada similarity berlesen). Semua keputusan di sini ialah rekod **development**; smoke sintetik, dev dan (jika kelak) akhir ialah rekod berasingan.
- Kegagalan atau ambiguiti: audit eksperimen dan hipotesis berasingan (kontrak critic AGENT.md), critic Opus 5.5, tiada perubahan saintifik tanpa pradaftar baharu.

## 4. Envelope operasi (diukur, bukan dijamin)

Peak RSS ≤4 GiB; ≤15 min latihan 100k pasangan per arm; ≤5 min bagi 1,000 query full-vocab. Jika dilampaui, rekod punca; tiada penurunan senyap.

## 5. Fasa C dan simulator

Fasa C (latihan konteks, H3) hanya bermula jika H1 mendapat GO. THRML hanya selepas H1 GO dan kelayakan data; dalam skop ini **tidak layak**: dirakam sebagai disekat dalam laporan. API konteks dan oracle (m=0/1/2) dilaksanakan dan diuji dalam Fasa A. Pindaan 51/G4-1 kekal ditahan. Tiada tuntutan cip.
