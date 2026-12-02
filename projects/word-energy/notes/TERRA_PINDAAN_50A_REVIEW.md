# Semakan bebas DRAF v2 Pindaan 50a

[Ukur] Draf `notes/PINDAAN_50A_DRAF_V2.md` pada commit `90c043f` belum beku. Semakan pada branch `sense-mechanism-gate`, HEAD `0914f2c`; Astra GPT-6.2 HIGH menyemak statistik secara bebas, sementara penulis mengira semula nombor, membaca artifak P41/P43 dan menguji fixture kecil tempatan. Laporan Opus juga tersedia dan dibaca; keputusan di bawah disokong pengiraan tersendiri seperti dinyatakan, bukan semata-mata memetiknya. Tiada SemCor, holdout, PW-EVAL, kunci `eval_*`, training, Modal, GPU, extro-sim atau hardware; tiada G4-0 atau simulasi penuh dijalankan. Hanya fail laporan ini diubah.

[Inferens] **Belum sedia dibekukan.** L1 berasaskan oracle dan pengasingan G4-1 adalah peningkatan yang berguna. Tetapi R2 masih mempunyai counterexample false rejection pada IID; p-value degenerat dua sisi dan andaian init belum cukup; penyebut CP serta kelas kawalan belum ditakrif secukupnya. Pindaan 50 asal kekal beku dan belum dijalankan.

## 1. Skor dan status blocker lama

| Komponen | Skor Terra | Sebab |
|---|---:|---|
| Measurement/FWER | 1.00/3 | Penyebut CP dan kelas diperjelas sebahagian, tetapi R2 ada counterexample IID dan had dua sisi belum sah. |
| Fail-closed/provenance | 1.25/2 | Manifest dan semua stage dirancang; belum dikod/dibuktikan, termasuk pengikat input. |
| Fidelity/hipotesis | .75/1.5 | Oracle L1 relevan, tetapi envelope dan kuasa trajectory belum dikalibrasi secara bebas. |
| Data/skop | 1.25/1.5 | FIT-dev dan G4-1 didedahkan; kawalan lama tidak sama saiz/schedule dengan run sasaran. |
| Operasi/rekod | .50/1 | Stage 0 membantu, tetapi masa keseluruhan dan butiran checkpoint resume belum diukur. |
| Sampler/G4-1 | 1.00/1 | Pemilihan sampler dan penggunaan cloud dipisahkan dengan jelas. |
| **Jumlah** | **5.75/10** | **Belum sedia dibekukan.** |

[Inferens] Astra memberi **6.0/10**, dengan verdict sama; perbezaan kecil datang daripada penilaian reka bentuk, bukan pertikaian angka. Kedua-dua skor menilai draf, bukan prestasi Ising. B1 Pindaan 50 ditangani secara idea bagi trace degenerat, tetapi kesahan R2 belum; B2 diperbaiki hanya jika N sebenar dinyatakan betul dan marginal claim benar; B3 ditangani dalam spec fail-closed, tetapi belum ada implementasi. Kuasa dua arah dan FIT-dev lebih telus, namun rare-basin dan penggunaan outcome `under-resolved` masih memerlukan definisi.

## 2. BLOCKER: R2 gagal kawalan false-positive walaupun IID

[Ukur] Draf §2 mengklasifikasikan trace bukan-degenerat dengan minoriti ≥5 dan `tau_hat≤4` sebagai testable. Ambil null **IID** `r=.01`, `ρ=0`, 32 rantai ×100, dan `b_i` bilangan 1 dalam rantai i. Peristiwa `Σb_i=63`, `max b_i≤5`, `Σb_i²≤183` mempunyai `mean=63/3200`, ESS yang dicap pada 3200 oleh `scripts/run_r5_thrml.py:153`–`159`, `τ̂=1`, `λ=32`, dan p normal `3.6358288e−8 < 5e−8`. Setiap keadaan dalam peristiwa memenuhi R-hat <1.034 dengan had finite count tersebut, dan tidak degenerat/under-resolved.

[Ukur] Astra membina counterexample ini dan penulis mengira semula dengan dynamic programming integer: kira konfigurasi 32 kumpulan dengan peralihan `D_i(k,s)=Σ_{j=0}^5 C(100,j)D_{i−1}(k−j,s−j²)`, mula `D_0(0,0)=1`, dan jumlahkan `D_32(63,s≤183)`. Nisbah kepada `C(3200,63)` ialah `.4696010803`; didarab `BinomPMF(63;3200,.01)` menghasilkan **`1.736793672e−7`**. Ini melebihi `α*=5e−8` dan `.01/72000=1.3888889e−7` sebagai kadar marginal bagi satu posterior. Ia tidak menetapkan kadar pooled sebenar atau verdict run, kerana pemberat campuran berbeza.

[Ukur] Fixture khusus 31 rantai masing-masing satu 1 pada indeks 0 dan 50, satu rantai hanya satu 1: `stats_fc` memberi `mean=.0196875`, `ess=3200`, `rhat=.9901098`, `degenerate=False`. Ia menunjukkan satu state dalam kelas tersebut; kadar peristiwa ialah kiraan DP di atas, bukan satu fixture ini.

[Inferens] Ini blocker bagi dakwaan FWER seragam. Ujian normal pada `λ≥20` dengan ambang amat kecil tidak menjamin ketepatan tail binomial diskret, walaupun data IID; menggantikan angka 20 atau menerima `τ̂` kecil tidak menyelesaikan kes ini secara automatik. Pertimbangkan ujian count exact apabila andaian IID disahkan, atau kaedah tail yang sah untuk kelas model/null yang dinyatakan; sebagai alternatif kekalkan L2 deskriptif tanpa jaminan deployable. Sebarang kaedah baharu perlu dikalibrasi dan dipradaftar secara prospektif.

## 3. P degenerat dan init tidak pegun

[Inferens] Bagi satu arah yang ditetapkan sebelum melihat output, peristiwa semua-0 ialah subset kepada bacaan pertama 0, maka di bawah marginal pegun `P(all-0)≤1−r`; kebebasan C rantai memberi `(1−r)^C`. Ini tidak bergantung pada struktur serial tertentu. Namun `hinton_init` dan warm-up terhingga belum membuktikan marginal setiap rantai sama dengan r atau kebebasan yang diperlukan; P41 menunjukkan init dan basin jarang penting. Jika marginal tidak diketahui, label inconclusive/under-resolved atau gunakan bound pasca-warm-up yang dibuktikan; jangan gelar sampel seimbang dengan oracle secara automatik.

[Ukur] Rumus draf memilih `(1−r)^C` untuk semua-0 dan `r^C` untuk semua-1 **selepas** melihat arah. Counterexample peraturan p-value dua sisi: `r=.5`, setiap rantai pegun dan bebas tetapi kekal pada nilai awal sepanjang masa. Kedua-dua hujung memberi p `2^-32`, sedangkan kebarangkalian mendapat salah satu hujung ialah `2^-31`; maka p itu bukan super-uniform pada semua tahap. Bound konservatif dua sisi `min(1,2×p_one_direction)` mengawal pemilihan arah di bawah andaian marginal dan kebebasan tersebut; ia tidak membetulkan nonstationary init.

[Inferens] Had satu arah ini sangat konservatif dan tidak cukup sensitif: contoh semua-0 pada r=.1 memberi `.9^32≈.0343` sedangkan data IID sepanjang 3200 jauh lebih mengejutkan. L1 dengan oracle boleh menangkap kesan gradien, tetapi degenerat yang tidak ditolak tidak boleh diberi cap pass atau membuktikan mixing basin.

## 4. Kawalan P41/P43: apa yang benar-benar ditandakan?

[Ukur] Pengiraan read-only daripada `.p43_results.json` 160 baris dan `.p41_results.json` menggunakan `N=32×1000=32000`, `tau=max(1,N/ess)`, minoriti `round(N min(mean,1−mean))`, dan `α=5e−8` berdasarkan §2 draf. Tiada trace mentah atau data latihan diperlukan. Kiraan p satu/two-tailed degenerat tidak menjejaskan hasil di bawah kerana semua baris kawalan yang dikira bukan degenerat.

| Kawalan | R2 tolak secara statistik | Under-resolved | Testable, tidak ditolak |
|---|---:|---:|---:|
| P43 OLD T1 | 0/20 | 20/20 | 0/20 |
| P43 OLD T2 | 0/20 | 20/20 | 0/20 |
| P43 OLD T3 | 0/20 | 20/20 | 0/20 |
| P43 OLD C0 | 0/20 | 0/20 | 20/20 |
| P43 CF semua T1/T2/T3/C0 | **0/80** | **0/80** | **80/80** |

[Ukur] P41 E seed 0 T1: mean `.381125`, oracle `.4091774932`, ESS `32000`, R-hat `1.0002484`, testable dan p normal `1.86098e−24`; ia **ditolak** jika oracle digunakan. `notes/TERRA_P41_REVIEW.md:11` merekod basin B tidak dilawati walaupun h bukan degenerat.

[Inferens] Jika “ditandakan” dalam §5 bermakna **statistical rejection**, sasaran ≥18/20 OLD T1 dan T2 tidak tercapai: 0/20 setiap satu kerana semua under-resolved. Jika bermakna **reject ATAU under-resolved/inconclusive**, kedua-duanya 20/20 dan CF/C0 0; draf tidak menyatakan semantik itu. Freeze kelas dan fail/pass secara jelas, jangan kira inconclusive sebagai pass. Kawalan post-hoc ini menggunakan N=32000 berbanding cadangan M3 N=3200, jadi bukan kalibrasi langsung kadar G4.

## 5. CP, strata dan LOO

[Ukur] Secara bebas `scipy.stats.beta.ppf(.95,8,10**8−7)=1.314811339e−7`; darab 72000 `.00946664`. `binom.cdf(7,10**8,5e−8)=.8666283`; kebarangkalian semua-sifar untuk `r=.01,ρ=.8` ialah `.99^32×.998^3168=.001276089`. Angka CP dan probabiliti lulus dalam §4 hanya untuk **100 juta draw strata nyata**, bukan untuk jumlah yang juga merangkumi tekanan.

[Ukur] Jika 100 juta dibahagikan sama antara enam nilai ρ, hanya kira-kira 66.67 juta berada dalam empat strata nyata; pada 7 rejection, upper ×72000 ialah **`.01419996`**, bukan `.00947`. Jika semua 100 juta adalah nyata dan dibahagi sama kepada 28 stratum, dengan `q=5e−8` dan andaian count stratum bebas, `P(mana-mana >2)=1−BinomCDF(2,3571428,q)^28≈.022997`. Ini **false-fail** untuk andaian itu sahaja, bukan probabiliti bagi data/strata draf yang belum ditakrif.

[Inferens] Pooled CP sah untuk kadar purata campuran i.i.d. yang benar-benar disimulasikan; ia tidak memberi jaminan setiap stratum atau urutan posterior G4 adaptif. Pengawal ≤2 setiap stratum ialah penggera, bukan sijil per-stratum serentak. Malah jika 28 stratum sama besar daripada 100 juta dan tiada rejection, bound CP Bonferroni serentak 95% setiap stratum ialah kira-kira `1.772e−6`; untuk membuktikan satu had marginal `.01/72000` dengan sifar rejection diperlukan kira-kira **45.56 juta draw setiap stratum**. Draf belum mentakrif tujuh bin r dan sampel P48 tidak semestinya seimbang; bekukan exposure, N, target dan cara mengurus uncertainty.

[Ukur] Di bawah ilustrasi **pelanggaran bebas** pada q=.01 bagi 300 langkah, pengiraan dynamic programming untuk syarat ≤3 dan tiada tiga berturut-turut memberi false-fail `.3527813`; pada q=.005: `.0651786`, q=.02: `.8514955`. Ini bukan kadar sebenar LOO; langkah berkorelasi dan envelope dianggarkan. `1−BinomCDF(3,300,.01)=.3527662` ialah komponen >3 sahaja.

[Inferens] Sembilan daripada sepuluh fold LOO berkongsi sembilan trajectory dan tidak bebas; ia tidak menunjukkan kadar lulus 99% atau false-fail terkawal. Bekukan toleransi praktikal, kalibrasi aturan **seluruh trajectory** termasuk semua checkpoint, kemudian sahkan pada trajectory IID yang berasingan dengan uncertainty. `η*` hanya empat anjakan logit positif dan tiga seed: bukan had yang menjamin tiada bias sebarang bentuk/arah di atas η; tambah bias negatif, setempat dan bentuk lain, serta elakkan dakwaan setara populasi.

## 6. ESS, rare basin dan tujuan hardware

[Ukur] P48 `.p48_rows.json.gz`, menggunakan **oracle dan tau sahaja**: 14,400 baris, median `τ̂=1.0155653`, maksimum `3.0916060`, `0/14400` melebihi 4. `τ≤2.8` yang dirujuk ialah P44 (`ISING_B_RESULTS.md:2377`), bukan P48. Bagi Markov dua-state finite n=100 dan `ρ=.55`, faktor varians tepat untuk purata satu rantai ialah `1+2Σ_(k=1)^99(1−k/100)ρ^k = 3.39012`; had 4 bukan jaminan τ sebenar ≤4.

[Ukur] Simulasi kecil post-hoc lokal, bukan G4: seed 125, 2,500 set rantai stasioner setiap ρ, r=.5, 32×100, `markov_chains` dan `stats_fc`. Pada ρ=.55, purata `τ̂=3.408` (SE `.0167`), median `3.349`, `τ̂>4` sebanyak `.232`; teori faktor finite `3.390`. Pada ρ=.8, purata `τ̂=8.556`, teori finite `8.6`. Pada ρ=0, lantai `max(1,τ̂)` menaikkan purata kepada `1.0965`. Ini menunjukkan varians/selection yang besar dan clipping, bukan bukti universal bias besar dalam semua setting.

[Inferens] Jika 48 posterior bebas dan masing-masing `.232` unresolved, peluang ≥3 ialah `binom.sf(2,48,.232)≈.99963`; had 5% boleh sering menjadikan langkah inconclusive dekat sempadan stress. Andaian bebas ini ilustratif. Pemilihan hanya `τ̂≤4` memilih estimator kecil pada ρ tinggi dan boleh mengubah false rejection; normal/binomial dengan `n_eff` anggaran tidak automatik terkalibrasi.

[Inferens] L1 mengukur kesan pada gradien yang dikira exact **pada θ dan minibatch sama**, dan trajectory; ini bernilai untuk k≤2 pada simulator. Freeze definisi `Q.audit`, denominator, threshold kosong dan masa keputusan sebelum optimizer update; relatif error dan kosinus tidak menyatakan had norm mutlak apabila gradien hampir sifar. L1/L2 memerlukan oracle yang tersedia pada fixture ini; untuk k>2 atau backend Z1 oracle mungkin terlalu mahal atau tiada. Lulus tidak membuktikan kaedah tanpa oracle, semantik, full-state I/O, CF host latency atau kelajuan cip. Ramalan yang masih boleh gagal: window baharu mempunyai basin yang CF satu-cue tidak tukar atau bias gradient kecil terkumpul selepas beberapa ratus update. Pesaing terkecil: kernel sasaran betul tetapi estimator/initialization dengan bajet terhad salah mengenal pasti mixing.

## 7. Fail-closed dan operasi

[Inferens] §7 memperbaiki B3 secara spesifikasi, belum dalam kod. Selain NaN, nilai integer dan uniqueness, ikat manifest atomik kepada hash spec/kod/dependency/data yang dibenarkan, seed dan per-stratum counts/denominators; tolak ID hilang/berganda, fail yang rosak, campuran versi dan total berbeza, keputusan separa atau stage lama. `power` perlu 80 sel unik yang benar-benar dijana; rekod semua ralat/under-resolved termasuk restart.

[Inferens] Masa 2.5–4 jam belum terbukti. Warm `.41–.93 ms/test × 10^8 / 11` memberi sekitar 1.0–2.4 jam **ideal untuk satu kernel sahaja**, tanpa overhead, persaingan 11 proses, memori, IO atau calibration trajectories. Tahap 0 perlu mengukur throughput multiproses dengan campuran/saiz chunk sebenar dan beberapa langkah trajectory, kemudian unjuran serta ambang henti masa/disk; baca hanya pw4 keys. Tiada bayaran GPU untuk G4-0.

## 8. Lean

[Lean] Dari `theory/` menggunakan Lean 4.36.0 project pin, tanpa fail dalam repo, arahan `lake env lean --stdin` pada input berikut memberi **exit 0**; `#print axioms` menghasilkan `[propext, Classical.choice, Quot.sound]`, tiada `sorryAx`:

```lean
import Mathlib.Tactic.NormNum
theorem bound_if_uniform : (72000 : ℚ) * (132 / 1000000000) < 1 / 100 := by norm_num
#print axioms bound_if_uniform
```

[Lean] Teorem memeriksa aritmetik `.009504 < .01` jika had per-ujian `1.32e−7` sah untuk ≤72000 ujian; ia tidak membuktikan nilai CP, union bound probabilistik, independence/stationarity, pelaksanaan R2 atau kesahan bound marginal. Kiraan CP dan DP ialah Python/SciPy berasingan, bukan bukti Lean. Tiada fail Lean kekal dicipta.

## Perubahan wajib sebelum beku

[Inferens] **BLOCKER:** (1) ganti/klasifikasikan semula R2 testable dengan tail yang mempunyai jaminan untuk model dan domain yang dinyatakan, termasuk counterexample IID `r=.01`; (2) jadikan ujian degenerat dua arah sah dan bekukan andaian init/rantai atau `inconclusive`; (3) tetapkan `N_nyata`, domain campuran, denominator dan tuntutan FWER/strata; (4) takrif “ditandakan” dan kesan `under-resolved` kepada gate/update. Jangan berpura-pura R2 telah lulus pada P43 apabila ia mengelaskan OLD sebagai under-resolved.

[Inferens] **MAJOR:** freeze toleransi L1 praktikal dan lawan false-pass serta kuasa trajectory pada seed bebas; rekod bacaan basin/no-oracle; sahkan input/stage/manifest dan resumed identity; ukur masa multiproses. 80 sel kuasa dua arah dalam logit baik sebagai reka bentuk, tetapi perlu loss/eta praktikal dan uncertainty; FIT-dev mesti kekal didedahkan. G4-1, semantik, HF dan hardware memerlukan keputusan berasingan.

## Satu tindakan seterusnya

[Inferens] Sediakan **satu draf v3 prospektif untuk semakan**, yang membekukan semantik reject/inconclusive, kaedah tail yang menangani counterexample IID, denominator/domain FWER dan aturan L1/trajectory; jangan jalankan atau membekukan G4-0 berdasarkan draf v2 ini.
