# Semakan bebas DRAF v3 Pindaan 50a

[Ukur] Disemak 3 Disember 2026, draf `notes/PINDAAN_50A_DRAF_V3.md` commit `90909b6`, branch `sense-mechanism-gate`. Astra GPT-6.2 HIGH memeriksa rule A, pemilihan domain, CP dan kod secara bebas; pengiraan utama diulang oleh Terra pada CPU. Laporan Opus v3 **tidak dibuka**. Tiada SemCor, holdout, PW-EVAL atau `eval_*` dibuka; tiada Modal, GPU, extro-sim atau kerja berbayar. Draf, protokol dan kod tidak diubah. Perubahan hanya laporan ini dan `theory/P50aV3Terra.lean`.

[Inferens] **Keputusan: REKA SEMULA bahagian pensijilan L2 sebelum dibekukan.** Rule A menyelesaikan counterexample IID tertentu dalam v2 dan pilot menunjukkan konservatisme pada empat titik r yang diuji dalam strata nyata. Namun satu counterexample baharu dengan `r=.025, ρ=.55` berada **dalam domain nyata** dan mempunyai kadar penolakan marginal melebihi had yang diperlukan, walaupun trace melepasi `τ̂≤4`. L1 exact masih bernilai sebagai laluan berasingan; keputusan ini bukan dakwaan model IB2 gagal.

## Skor dan verdict

| Komponen | Skor | Sebab |
|---|---:|---|
| Pengukuran/FWER | 1.0/3 | Pilot berguna, tetapi counterexample dalam domain, pemilihan dan dakwaan pointwise belum selamat. |
| Fail-closed/provenance | 1.25/2 | Digest/stage dirancang, tetapi kod array r merentas chunk salah dan driver akhir belum ditunjukkan. |
| Fidelity/hipotesis | .9/1.5 | L1 serta bias setempat baik; kuasa dan aturan trajectory belum dikalibrasi bebas. |
| Data/skop | 1.25/1.5 | FIT-dev dan sempadan G4-1 didedahkan; bin endpoint dan campuran belum lengkap. |
| Operasi/rekod | .55/1 | SHA/cold/ujian direkod; kos run penuh dan guard perlu lebih kukuh. |
| Sampler/G4-1 | 1/1 | G4-1 dan kelulusan dipisahkan. |
| **Jumlah** | **5.95/10** | **Reka semula pensijilan L2 dahulu.** |

[Inferens] Astra HIGH memberi **5.0/10** dan juga menyarankan supaya pensijilan L2 tidak dibekukan; perbezaan skor ialah pertimbangan subjektif, bukan perbezaan kesimpulan. Skor ini ialah penilaian reka bentuk dan bukan prestasi semantik atau cip. Bukti counterexample mendapat keutamaan berbanding skor. B1 asal diperbaiki pada kes degenerat tertentu dan B2 pada aritmetik CP, tetapi bukan jaminan penuh; B3 hanya ditangani dalam spec, belum disahkan pada kod `decide` baharu. N2 v2 diperjelas dengan `ditandakan = reject ∨ unresolved ∨ out-of-domain ∨ degenerat λ>7` (§5), tetapi itu bukan semua statistik rejection atau bukti mixing.

## 1. BLOCKER: rule A gagal had marginal dalam domain nyata

[Ukur] Draf §2.4–§2.5 (`PINDAAN_50A_DRAF_V3.md:23`–`33`) menetapkan `τ_max=4`, N=3200, normal jika `800·min(r,1−r)≥20`, dan menolak jika `p<2e−7`. Astra mencadangkan counterexample null stasioner Markov **`r=.025, ρ=.55`**, kedua-duanya dalam domain nyata. Pada K=172 bacaan 1, `λ_A=20`, `z=5.208474357`, `p=1.90399658e−7` dan trace bukan degenerat/kurang-minoriti.

[Ukur] Terra mengira secara bebas taburan bilangan satu rantai melalui recurrence dua keadaan sepanjang 100 bacaan, kemudian convolution 32 rantai untuk subperistiwa `172≤K≤217`, bilangan 1 setiap rantai `≤21` dan `Q=Σ_i b_i²≤Qmax(K)`, di mana `Qmax(K)=floor((4·31·K·(3200−K)+3199·K²)/(32·3199))`. Ketaksamaan Q adalah cukup untuk `τ̂≤4` mengikut `chain_stats`; peristiwa ini testable dan menolak, jadi peluangnya ialah **lower bound** false rejection. Nilai DP floating-point `4.6217465149e−7`, melebihi kedua-dua `α*=2e−7` dan `.01/43200=2.314814815e−7`. Kiraan ialah numerik pada null model yang ditetapkan, bukan hasil G4-0 atau jaminan tentang THRML.

```python
# CPU setempat; tiada data projek dibuka. r=.025, rho=.55
import numpy as np
r=.025; rho=.55
p=np.zeros((2,101)); p[0,0]=1-r; p[1,1]=r
a=r*(1-rho); b=r+rho*(1-r)
for _ in range(99):
    t=np.zeros_like(p); t[0]=(1-a)*p[0]+(1-b)*p[1]
    t[1,1:]=(a*p[0]+b*p[1])[:-1]; p=t
w=p.sum(0)
qmax=lambda k:(4*31*k*(3200-k)+3199*k*k)//(32*3199)
u=217; d=np.zeros((u+1,qmax(u)+1)); d[0,0]=1
for _ in range(32):
    e=w[0]*d
    for j in range(1,22): e[j:,j*j:]+=w[j]*d[:-j,:-j*j]
    d=e
print(sum(d[k,:qmax(k)+1].sum() for k in range(172,218)))
```

[Ukur] Astra turut melaporkan pengiraan integer fixed-point dengan pembundaran ke bawah menghasilkan lower certificate `532846247302/1152921504606846976 ≈4.62170447e−7`; Terra tidak menjalankan semula certificate integer itu, tetapi menjalankan recurrence floating di atas dan mengesahkan ambang normal dengan SciPy. Penemuan ini tidak membuktikan FWER G4 untuk satu urutan sebenar melebihi 1%; ia menyangkal **had marginal seragam** yang digunakan untuk menyimpulkan jaminan tersebut.

[Inferens] Varians tetap 4 tidak menjadikan tail binomial yang dibulat atau normal sah secara umum untuk jumlah Markov berkorelasi. `τ̂≤4` ialah peristiwa yang dipilih menggunakan data dan boleh membenarkan trace bertail besar. Label domain berdasarkan estimator bising tidak membuktikan `ρ` sebenar. Pertimbangkan distribution-free/Markov-count bound yang benar-benar sah pada domain model, atau L2 **deskriptif tanpa tuntutan FWER**; kaedah count Markov exact bergantung pada andaian dan parameter ρ, jadi tidak automatik sah untuk PT+CF.

## 2. Penjaga langkah tidak menyelesaikan selection

[Ukur] Artifak `.g4_null_pilot.json` merekod pada `ρ=.85,r=.1` 51 penolakan pada `1e−7` daripada 20 juta janaan, dengan hanya 3,723 testable. Oleh sebab `2e−7` lebih longgar, kadar penolakan pada ambang draf sekurang-kurangnya `51/20,000,000=2.55e−6` **unconditional**, atau 12.75× `2e−7`; conditional atas testable ialah `51/3723≈.0137`. Tiada dakwaan bahawa 51 ialah count tepat pada ambang `2e−7`.

[Inferens] Had `unresolved+out-of-domain≤5%` bagi 48 posterior membenarkan sehingga **dua** masalah dalam satu langkah; ia mengawal pecahan label, bukan `ρ` sebenar setiap posterior atau kadar conditional false rejection. Pilihan dua state berisiko tinggi bersama 46 state mudah tidak automatik menjadikan dua state itu selamat. Even jika ρ sama bagi semua posterior simulasi, pilih satu `r=.025` dan 47 `r=1e−9` dengan ρ=.55: dalam null stasioner, peluang 47 trace semuanya sifar sekurang-kurangnya `1−47×3200×1e−9=.9998496` (union bound); di bawah rule implementasi, degenerat `λ≤7` tidak termasuk bajet unresolved. Dengan posterior bebas, event buruk di atas boleh berlaku dalam langkah yang diterima. Ini counterexample skop model null; status degenerat selepas `hinton_init` tidak pegun mesti berasingan/inconclusive jika marginal tidak dijamin.

[Inferens] Penjaga tahap langkah perlu diukur **bersyarat pada lulus penjaga**, menggunakan unit bebas yang jelas dan komposisi heterogen yang dipradaftar, termasuk correlations dan θ adaptif. Hanya melaporkan kadar posterior yang tinggal tidak memberi had selection atau memberi kelulusan optimizer secara automatik. L1 exact tidak membuktikan keadaan basin tersembunyi bercampur, terutama tanpa oracle di k>2/Z1.

## 3. CP, strata dan masalah pensampelan r

[Ukur] Semakan setempat `scipy.stats.beta.ppf(1-.05/28,k+1,50000000-k)`:

| Penolakan k | Upper CP serentak | ×43,200 |
|---|---:|---:|
| 0 | `1.2655873e−7` | `.00546734` |
| 1 | `1.7177001e−7` | `.00742046` |
| **2** | **`2.1065285e−7`** | **`.00910020`** |
| 3 | `2.4644053e−7` | `.01064623` |

[Ukur] Aritmetik ≤2 bagi 50 juta/stratum adalah betul; versi draf `90909b6` yang dibaca hanya menyatakan **≤2**, tiada lagi baris lama `≤1` dalam §4. Di bawah anggapan 28 count strata benar-benar bebas dan kadar setiap satu `2e−7`, `P(X≤2)=.0027694` setiap stratum dan peluang semua 28 lulus kira-kira `2.44e−72`. Ini **illustrasi false-fail**, bukan ramalan pilot sebenar: rate rule A boleh lebih kecil daripada nominal. Gate yang konservatif boleh sah tetapi perlu kuasa/kelayakan dinyatakan.

[Inferens] CP per stratum menjamin bound bagi **purata di bawah taburan dalam-bin yang disampel**, dengan syarat sampling dan kiraan sesuai; ia membenarkan reweighting antara 28 strata **hanya jika taburan conditional dalam setiap stratum kekal sama**. Ia tidak membuktikan had pointwise untuk setiap r dalam bin, untuk r dipilih adaptif, ρ di antara empat titik, atau pertukaran arbitrari dalam-bin. `log-seragam` pada `(0,.001)` juga tidak mempunyai normalisasi tanpa had bawah positif; endpoint/bentuk untuk bin hampir 1 perlu spesifik. §4 mendakwa sebarang campuran/semua r, sedangkan §10 mengehadkan pada campuran dijana; dua pernyataan ini mesti diselaraskan kepada bukti sebenar.

[Ukur] `scripts/g4_vec_jax.py:73`–`80` menyatakan array `r_value` boleh sepanjang `n_tests`, tetapi setiap chunk menggunakan `np.resize(np.asarray(r_value), chunk)` tanpa offset `done`. Contoh `[.1,.2,.3,.4]`, chunk 2 menghasilkan `[.1,.2]` **untuk kedua-dua chunk**, bukannya `[.1,.2]` kemudian `[.3,.4]`. Pilot menggunakan scalar r per sel (`scripts/modal_g4_null.py:46`), jadi dapatan ini tidak membatalkan pilot scalar; ia blocker untuk reka bentuk full-bin/mixture jika laluan array dipakai.

## 4. Null peringkat langkah dan integer rounding

[Ukur] Pada `n=96,000,000`, `k=14`, CP one-sided 95% ialah `2.27984219e−7`; darab 43,200 `.00984892`, dengan syarat 96 juta benar-benar ujian sah dan bebas pada kadar sama. Jika terdapat langkah yang ditolak oleh domain guard, denominator yang lulus adalah lebih kecil. Dengan 14 rejection, bilangan minimum untuk aritmetik `43200×U≤.01` ialah **94,549,616 ujian yang layak**, bersamaan sekurang-kurangnya 1,969,784 langkah lengkap ×48. Jangan menggunakan 96 juta sebagai denominator selepas mengecualikan langkah.

[Inferens] `ρ` dikongsi 48 posterior dalam satu langkah dan selection bergantung pada keseluruhan langkah; posterior dalam satu langkah boleh berkorelasi. CP binomial atas 96 juta sebagai seolah-olah 96 juta unit i.i.d. tidak dibenarkan tanpa bukti. Gunakan unit langkah bebas dan estimand/family allocation yang dibekukan, atau kaedah cluster-aware yang memberi had valid; jelaskan keyakinan serentak bagi strata dan langkah, dan joint budget L1/L2 jika membuat claim keseluruhan.

[Ukur] Peraturan `k=floor(K/4+1/2)=(K+2)//4` mengelakkan ties-to-even; dalam `scripts/g4_vec.py:52` dan `g4_vec_jax.py:48`. Pada 3200 bacaan berkorelasi, `K/4` dibulat bukan pemerhatian binomial(800,r) yang sebenar; ketepatan `scipy.binomtest` untuk binomial 800 tidak menjadikan p itu exact untuk count Markov. Boundary `λ_A=20` juga perlu diuji dari kedua-dua sisi serta setiap p hampir threshold.

## 5. L1, L3, kuasa dan hipotesis

[Inferens] L1 exact pada θ/minibatch yang sama ialah cara tepat untuk mengukur **kesan gradien pada skop k≤2**, tetapi ralat purata `G` boleh menyembunyikan satu langkah besar; `D` dan `Lm` checkpoint memberi gambaran tambahan bukan jaminan setiap update. Bekukan toleransi praktikal dan aturan berhenti sebelum update; kira juga impak raw gradient, clipping dan optimizer. Dua puluh replikasi LOO berkongsi data; semua 60 lulus atau tidak bukan ukuran bebas yang telah ditentukur untuk trajectory baharu. `η*` berdasarkan grid dan tiga seed tidak membuktikan tiada sebarang bias ≥η*: arah, localized alternative, variasi seed dan ketidakmonotonan perlu dinyatakan. §12 meminta bias negatif sedangkan §3 menyenaraikan η positif sahaja: pembetulan perlu eksplisit.

[Ukur] L3 draf §5 kini mengira `unresolved/out-of-domain` sebagai ditandakan, mengatasi kekaburan v2. Artifak P41/P43 dan kawalan 32,000 bacaan telah digunakan untuk membentuk reka bentuk, jadi post-hoc; canary baharu N=3200 diperlukan. Test `tests.test_g4_vec` dan `tests.test_g4_vec_jax` pada backend CPU: **5/5 lulus**, exit 0. Ujian ini memeriksa parity pada fixture, bukan kalibrasi tail 2e−7, independent chains, step selection, atau semua parameter. Pilot memilih A selepas melihat smoke yang menunjukkan B gagal; pendedahan itu wajar dan pilot tidak sama dengan validasi confirmatory baharu.

[Inferens] Null Markov pegun dua keadaan bukan output lengkap PT+CF dengan hinton_init, cluster flips, swaps, basin tersembunyi dan θ adaptif. L1 dan L2 menggunakan oracle, jadi lulus pada k≤2 hanya melesenkan perbandingan simulator yang diuji; ia tidak membuktikan training panjang, semantik, hasil pada Z1, atau diagnosability k>2 tanpa oracle. Prediksi yang boleh gagal: ralat kecil terkumpul atau basin baharu tidak dicampur pada θ lain. Pesaing terkecil: sampler boleh betul tetapi measurement/selection menghasilkan false alarm, atau posterior h nampak baik sementara basin tersembunyi tidak bercampur.

## 6. Fail-closed, masa dan pendedahan

[Ukur] Kernel JAX SHA-256 tempatan `f771fd5a8d72eb36ca765d7e020d2289a1476078ee66c9f0b64bd308068ab41b` sama dengan `.g4_null_pilot.json`; artifak ialah pilot remote yang telah direkod, bukan job yang dilancarkan oleh semakan ini. Draf menyatakan `x64:false` dalam metadata awal dibaca sebelum import kernel; oleh itu paparan itu sahaja tidak membuktikan precision sebenar. Fail pilot/kod/test mempunyai lokasi dan kaveat dalam §0.

[Inferens] Fail-closed masa depan perlu hash penuh spec/kod/env/data yang dibenarkan, ID/seed dan rentang setiap chunk, parameter r yang benar, jumlah, integrity, strata, status class dan fail/timeout; `null_cell` array slicing memerlukan regresi `n_tests>chunk`, campuran unik dan partial final chunk. Guard dalam driver pilot memeriksa masa **antara sel** (`modal_g4_null.py:43`–`46`), bukan semestinya hard spend cap ketika sel sedang berjalan atau kos retry/startup; sebarang job baharu memerlukan approval dan budget khusus. Anggaran 0.6–1.2 USD / 30–45 min dalam draf ialah unjuran, bukan invois atau masa sebenar G4-0. Tiada job baharu dibenarkan oleh laporan ini.

## 7. Lean

[Lean] Fail baharu `theory/P50aV3Terra.lean`, Lean 4.36.0/Mathlib pin: dari `theory/`, `lake env lean P50aV3Terra.lean` memberi **exit 0**. `#print axioms average_does_not_bound_pointwise` dan `#print axioms family_arithmetic` masing-masing `[propext, Classical.choice, Quot.sound]`; tiada `sorryAx`.

[Lean] Teorem pertama: bagi rasional `u>0`, `(0+2u)/2=u` tetapi `2u>u`, iaitu purata suatu bin sahaja tidak membatasi semua nilai pointwise. Kedua: `43200×(211/10^9)<.01`, aritmetik konservatif bagi CP yang dikira numerik. Lean **tidak** membuktikan CP, union bound kebarangkalian, recurrence Python, kebebasan, pemilihan domain atau kesahihan sampler. Formula DP dan CP disemak numerik berasingan.

## Pembetulan wajib dan teks pengganti

[Inferens] **BLOCKER 1 (tail/selection):** ganti §2.4 dan tuntutan §4 dengan kaedah yang sah bagi kelas null dipradaftar, termasuk fixture `r=.025,ρ=.55` dan penilaian conditional langkah, atau nyatakan L2 deskriptif tanpa jaminan FWER. Cadangan teks: “L2 ialah diagnostik; tiada jaminan pointwise/conditional atau FWER untuk PT+CF sehingga kaedah tail, selection dan domain disahkan secara prospektif.”

[Inferens] **BLOCKER 2 (domain/campuran):** ganti “supaya had berlaku untuk mana-mana r” dan “sebarang campuran” dengan “CP membatasi kadar purata bagi setiap taburan sampling dalam-bin yang dinyatakan, pada tahap keyakinan serentak; ia tidak membatasi setiap r atau taburan adaptive.” Tetapkan endpoint positif untuk log-uniform, ρ dan exposure; selesaikan percanggahan §4/§10 dan verdict §8 `null agregat`.

[Inferens] **BLOCKER 3 (kod):** jangan gunakan `null_cell` dengan array r sehingga slicing `[done:done+b]`, padding dan semua ID diuji, termasuk final partial; rekod digest dan set data sebenarnya digunakan. Scalar pilot kekal sebagai bukti terhad.

[Inferens] **BLOCKER 4 (langkah):** tetapkan denominator sebenar, unit independent/cluster-aware, syarat ≥94,549,616 eligible **hanya jika** CP binomial i.i.d. dibuktikan, dan prosedur bound conditional selepas guard. Jangan memberi gate pass kepada trace inconclusive; tetapkan tindakan sebelum update.

[Inferens] **MAJOR:** bekukan tiga seed, tanda positif/negatif dan bias setempat, margin praktikal L1/trajectory, validasi bebas dan uncertainty; bezakan hasil canary lama/baru, kuasa sebenar dan had oracle, dan nyatakan `p_deg` hanya di bawah andaian marginal/kebebasan yang dibuktikan. Nilai 5.95/10 tidak memberi kebenaran G4-0/G4-1 atau bukti cip.

## Satu tindakan seterusnya

[Inferens] Sediakan **satu draf v4** yang menjadikan L2 deskriptif atau menggantikannya dengan kaedah tail dan step-level selection yang sah, memasukkan counterexample `r=.025,ρ=.55`, slicing array r dan definisi campuran; minta semakan baharu sebelum membekukan atau menjalankan G4-0.
