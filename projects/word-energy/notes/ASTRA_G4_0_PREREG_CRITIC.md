# Kritik bebas G4-0 / Pindaan 50 — BAIKI DAHULU

[Ukur] Tarikh 2 Disember 2026. Semakan dibuat selepas komit pradaftar `6812c81` dan kod `9fdb51d`; bertentangan dengan premis permintaan bahawa ia masih draf, protokol baris 3977 sudah menyatakan **beku**. Kritik ini bukan kebenaran mengubah atau menjalankan protokol. Sebarang pembetulan perlu pindaan baharu prospektif yang mengekalkan sejarah; G4-0 sedia ada dan verdict yang mungkin terhasil tidak diubah. G4-1 ialah pindaan berasingan yang belum dibenarkan (`notes/SENSE_MECHANISM_GATE_PROTOCOL.md:3932`).

[Ukur] Astra GPT-6.2 HIGH menyemak statistik dan reka bentuk secara bebas; penulis menyemak semula angka counterexample, had binomial, kod dan bukti Lean setempat. Tiada SemCor, holdout, PW-EVAL atau kunci `eval_*` dibuka, tiada training, Modal, extro-sim atau hardware dijalankan, dan tiada protokol, kod atau MLflow diubah.

## Markah Astra: 5.0/10

| Komponen | Markah | Asas |
|---|---:|---|
| Pengukuran dan FWER | 0.75/3 | Peraturan dinyatakan, tetapi counterexample null di bawah spesifikasi menghasilkan penolakan palsu. |
| Fail-closed dan provenance | 0.50/2 | `final` dan cache chunk tidak menjamin semua identiti, stage dan nilai sah. |
| Fidelity dan hipotesis | 0.75/1.5 | Tiga seed dan kawalan IID baik; margin dan kuasa untuk bias kecil belum dibuktikan. |
| Data dan sempadan skop | 1.25/1.5 | Allowlist dan pemisahan G4-1 jelas; FIT-dev bukan test bebas. |
| Operasi dan rekod | 0.75/1 | Lokal tanpa kos cloud dan ada resume, tetapi integriti resume belum kukuh. |
| Keputusan sampler / G4-1 | 1/1 | Menangguhkan pemilihan dan latihan kepada pindaan lain adalah tepat. |

[Inferens] Skor ialah penilaian reka bentuk G4-0, bukan skor semantik IB2 atau penilaian semula port GPU. Ia tidak menggantikan blocker dan bukan bukti bahawa model gagal.

## BLOCKER 1 — null sah boleh menghasilkan penolakan palsu yang sistematik

[Ukur] Protokol `notes/SENSE_MECHANISM_GATE_PROTOCOL.md:3940` menetapkan `r=.01`, `ρ=.8`, 32 rantai stasioner dengan 100 bacaan setiap satu sebagai salah satu sel stress. `scripts/run_g4_0.py:24`–`50` memberikan kepada trace semua sifar: `ESS=3200`, `mix_ok=True`, `λ=32`, `z*=−5.6853524`, `p=1.3054316e−8`, iaitu penolakan pada `α*=1e−7`. Panggilan bebas setempat `zstar_test(np.zeros((32,100)), .01)` menghasilkan nilai ini.

[Inferens] Di bawah generator Markov yang dipradaftar, satu rantai bermula pada 0 dengan peluang `.99` dan kekal 0 setiap langkah dengan peluang `.998`. Dengan permulaan/rantai bebas, kebarangkalian kesemua 3,200 bacaan sifar ialah `.99^32 × .998^(32×99) = 0.001276089`. Ini bukan bukti sampler sebenar mengalami kejadian yang sama; ia ialah counterexample kepada kalibrasi **model null yang spesifikasi sendiri pilih**. Sel simetri `r=.99` memberi nilai sama.

[Ukur] Oleh sebab separuh draw berasal daripada 11 stress `r` sama peluang dan `ρ` dipilih sama peluang daripada empat nilai, kedua-dua sel tersebut sahaja menyumbang kadar penolakan pooled sekurang-kurangnya `0.001276089/44 = 2.90020e−5`, bersamaan **lebih kurang 2,900 penolakan dijangka** bagi `10^8` draw; had beku ialah 20. Ini jangkaan analitik, **bukan keputusan sebenar run G4-0**, dan tidak sendirinya menyatakan kebarangkalian tepat verdict gagal.

[Inferens] Punca langsungnya ialah trace degenerat mendapat `ESS=N` dan `mix_ok=True` secara takrif (`scripts/run_r5_thrml.py:157`; `scripts/run_g4_0.py:31`–`32`). Kesemua rantai berada dalam satu keadaan tidak menunjukkan mixing yang baik. Penggunaan `n_eff` anggaran untuk membentuk binomial juga bukan ujian binomial exact bagi bacaan Markov berkorelasi. `p` sahaja tidak mengkalibrasi kadar keseluruhan gagal kerana R-hat, ESS atau gate lain.

[Inferens] Pembetulan prospektif: tentukan pengendalian trace degenerat dan pergantungan Markov yang mempunyai kawalan tail sah di bawah andaian dinyatakan; jika maklumat tidak cukup, kelas `unresolvable` hendaklah berasingan daripada `mix_ok`. Uji false-positive dan false-pass pada sel individu serta keseluruhan keluarga, termasuk ρ, posterior ekstrem dan basin jarang. Jangan hanya menaikkan ambang atau membuang sel yang mendedahkan masalah.

## BLOCKER 2 — aturan lulus tidak menyokong dakwaan FWER

[Ukur] Protokol `:3949`–`:3953` menyasarkan `α*=1e−7` dan membenarkan sehingga 20 penolakan daripada `10^8`. Nilai 20/N = `2e−7` ialah anggaran titik, bukannya had keyakinan atas. Clopper–Pearson sehala 95% bagi 20/100,000,000 ialah `2.90620175e−7`; union bound bagi 72,000 ujian ialah **0.020925**, jika had marginal yang sama sah untuk setiap ujian. Pengiraan setempat: `scipy.stats.beta.ppf(.95,21,100000000-20)`.

[Inferens] Purata pooled antara sel tidak menjamin had conditional pada setiap `r,ρ`, pada posterior yang bergantung pada θ adaptif, atau pada keluarga keseluruhan. Lulus pada pooled sahaja tidak mengesahkan FWER `.01` mahupun `.015`; tetapkan sasaran tepat, had keyakinan Monte Carlo dan unit/keluarga ujian sebelum simulasi baharu. Union bound sendiri tidak memerlukan kebebasan, tetapi memerlukan had marginal yang sah bagi semua ahli keluarga.

## BLOCKER 3 — keputusan kod boleh lulus dengan input tidak sah

[Ukur] `scripts/run_g4_0.py:128`–`132` menyemak `delta > 0` tetapi hanya finite untuk `eps`, dan tidak menolak `rejections_at_alpha_star=NaN`: contoh lokal dengan semua `eps=-1`, `n_tests=N_NULL` dan rejection `NaN` mengembalikan **`g4_0_pass`**. `scripts/run_g4_0.py:168`–`171` tidak mewajibkan 40 power cell atau semua tiga rekod kalibrasi unik sebelum finalisasi; agregasi `:146`–`149` menjumlah fail chunk tanpa menyemak ID unik, julat kiraan, hash spec/kod/input atau jumlah yang dijangka bagi setiap chunk.

[Inferens] Wajibkan integer count dalam `[0,N]`, margin finite dan sah mengikut definisi, tiga seed/checkpoint unik, semua stage diwajibkan atau dikecualikan secara eksplisit, serta manifest chunk dengan spec/kod/data/seed hash, cardinality dan integriti atomik. `fixtures_ok` sebenar juga perlu membuktikan F2/F3, bukan sekadar membacanya sebagai naratif. Uji negatif, NaN, duplikasi, chunk lama dan stage tiada sebelum run baharu.

## MAJOR — fidelity, kuasa dan kebocoran keputusan

[Ukur] `:3956`–`:3961` menggunakan tiga seed, T=300, checkpoint 100/200/300 dan 10 replikasi IID M=1000. Margin `δ=3×median(d_iid)` dan `ε=3×median(|ΔL_iid−ΔL_exact|)` mengukur skala rujukan yang dipilih; tiada bukti dalam spec bahawa margin itu mempunyai kuasa mengesan bias kecil atau bermakna secara praktikal. S1 kekal `ib_b2_inconclusive`.

[Inferens] Kekalkan nilai IID sebagai diagnostik jika berguna, tetapi beku juga estimand, margin praktikal, risiko lulus palsu dan kuasa untuk bias berarah atau terkumpul; audit setiap posterior/gradien serta trajectory, bukan hanya norma pada tiga checkpoint. Laporan `TERRA_P45_P48_REVIEW.md:41`–`59` sudah menyatakan margin tiga kali median boleh longgar. Nilai seed, T dan baseline bagi G4-1 masih perlu diputuskan dalam pindaan baharu; G4-0 sahaja tidak menguji kelebihan semantik atau menggantikan B2/B2-d6/B1w/IB2 klasik.

[Ukur] `scripts/run_g4_0.py:79`–`84` hanya mencuba anjakan positif, dan `min(max(r+shift,1e−6),1−1e−6)` memotong kes melebihi 1, contohnya `.99+.05` menjadi `.999999` tetapi label masih `.05`. Kuasa bersifat deskriptif dan tidak mempengaruhi verdict.

[Inferens] Nyatakan anjakan sebenar, cuba kedua-dua arah yang sah, dan jangan menganggap `g4_0_pass` sebagai bukti kuasa jika jadual kuasa kosong atau tidak mencapai target yang dibekukan.

## MAJOR — sampler A4, data dan operasi G4-1

[Ukur] G4-0 hanya menjalankan simulator null dan trajektori classical exact/IID; ia **tidak** memilih atau melaksanakan A4 untuk G4-1 (`notes/SENSE_MECHANISM_GATE_PROTOCOL.md:3936`). `gpu_port/CRITIC.md:9` dan `:6` menyokong A4 hanya pada fixture Tesla T4, JAX 0.12.0.1, chunk 48 dan smoke dua update; latihan panjang tidak dibuktikan.

[Inferens] Sebelum G4-1, bekukan backend/versi dan kelas GPU, digest kod per job, audit cap jari posterior terhadap `fast_pt.pt_cf_cached`, fail-closed pada mismatch, serta pengesahan trajectory lebih panjang dan pengendalian posterior gagal **sebelum optimizer update**. P48 mempunyai risiko meneruskan selepas gagal di tengah run (`TERRA_P45_P48_REVIEW.md:45`); spesifikasi G4-0 tidak membaikinya kerana ia belum mengandungi driver G4-1.

[Ukur] F1 dalam `:3964` mengehadkan keys kepada `pw4_center` dan `pw4_cues`; r_pool menggunakan oracle P48 yang sudah dilog, bukan fail evaluasi baharu. `calib_seed` menggunakan FIT-dev untuk menentukan `ε` (`scripts/run_g4_0.py:109`–`121`), justeru dakwaan bahawa dev langsung tidak digunakan untuk pemilihan ukuran tidak tepat. Protokol melarang PW-EVAL/holdout/SemCor untuk G4-0.

[Inferens] Dokumentasikan bahawa FIT-dev digunakan untuk kalibrasi, bukan test bebas; pastikan pemisahan artikel, hash dan provenance, serta satu peraturan yang dibekukan sebelum sebarang ujian akhir. Jangan membuka mana-mana test terkunci untuk membaiki reka bentuk. Baseline semantik dan evaluasi sekali masih perlu didefinisikan dalam G4-1; tidak ada asas untuk mendakwa G4-0 sudah menyediakannya.

[Ukur] G4-0 dijadualkan lokal USD 0; detached cloud, retry/resume bagi GPU dan had kos cloud bukan ciri yang dipilih dalam protokol ini. Rujukan metadata MLflow hanya menyenaraikan sebahagian medan (`scripts/run_g4_0.py:178`–`181`); tiada arahan penerbitan HF dalam G4-0. Satu ujian lokal eksploratori 1,000 sampel stress campuran mengambil 4.73 s; penskalaan linear ideal 11 pekerja sahaja sekitar 12 jam, belum termasuk proses/stage lain dan bukan benchmark keseluruhan. Oleh itu anggaran 2–3 jam belum disokong oleh ukuran ini.

[Inferens] Pindaan G4-1 perlu menentukan cap/bajet dengan invois dan retry/startup, resume yang terikat spec/source/env/data hashes, serta sama ada driver detached sesuai dan dibenarkan. MLflow mesti merekod backend, tier, versi, hash, seed, sumber dan semua kegagalan. Pakej `.eqx` memerlukan ujian round-trip, config dan model card selepas keputusan latihan yang sesuai; G4-0 tidak membuktikan kesiapan penerbitan atau cip.

## MINOR — ujian sempadan dan status catatan

[Ukur] `tests/test_g4_0.py` lulus 7/7 dalam semakan lokal, tetapi ujian sempadan λ (`:29`–`32`) menerima kedua-dua mode dan tidak memaksa kedua-dua sisi ambang; input shape dan nilai selain `{0,1}` juga tidak ditolak dalam `zstar_test`. Lulus ujian sedia ada tidak merangkumi counterexample atau fail-closed di atas.

[Inferens] Tambah fixture dua sisi λ, input bentuk/encoding salah, tail underflow/endpoint dan jumlah/kesahan power tanpa mengubah keputusan beku. Keputusan P48 tetap `p48_invalid`; diagnostik pasca-hoc menyokong masalah alat ukur tetapi tidak menolak semua kemungkinan bias sampler.

## Lean 4

[Lean] Semakan bebas dari `projects/word-energy/theory`: `lake env lean --stdin` dengan `import Mathlib.Tactic.NormNum` dan pernyataan `theorem g40_bound_arithmetic : (72000 : ℚ) * (1 / 10000000) = 9 / 1250 := by norm_num`. Exit **0**; `#print axioms g40_bound_arithmetic` memberikan `[propext, Classical.choice, Quot.sound]`, tanpa `sorryAx`. Ini hanya menyemak aritmetik `72000×10⁻⁷=.0072`, bukan bahawa setiap p-value terkalibrasi.

[Lean] Astra juga melaporkan exit 0 dan tiada aksiom bagi ketaksamaan integer setara jangkaan dua sel >2900: `2900 * 88 * 100^32 * 500^3168 < 100000000 * 2 * 99^32 * 499^3168`, melalui `lake env lean --stdin` dengan `import Init`, `maxRecDepth 100000`, `maxHeartbeats 800000` dan `by decide +kernel`. Ini menyemak ketaksamaan setelah formula dan pemberat sel diandaikan; ia tidak mengesahkan generator Python, kesahan model null atau bilangan penolakan run sebenar. Formula dan angka utama dikira semula secara bebas di atas.

## Hipotesis dan keputusan

[Inferens] Ramalan G4-0 yang boleh gagal ialah kaedah baharu mengawal false alarm pada data seperti sampler dan mempunyai kuasa mencukupi untuk mengenal pasti bias yang relevan. Pesaing terkecil ialah **alat ukur/ESS gagal dalam trace jarang yang berkorelasi walaupun sampler sempurna**, bukan model IB2 yang semestinya salah. Bukti yang akan mengubah keputusan ialah kaedah degenerasi dan tail yang dibekukan semula, lulus kalibrasi sel/keluarga dengan ketidakpastian Monte Carlo serta kawalan fail-closed dan kuasa yang ditentukan sebelum data run baharu.

**[Inferens] Keputusan: BAIKI DAHULU.** Satu tindakan seterusnya yang terhad ialah menyediakan **pindaan prospektif pembaikan pengukuran G4-0** yang menangani tiga BLOCKER di atas dan membekukan semula aturan pengesahan sebelum sebarang simulasi atau latihan baharu.
