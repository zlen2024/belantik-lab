# Semakan semula G4-0 dan cadangan Pindaan 50a

[Ukur] Tarikh 2 Disember 2026; HEAD diperiksa `e51b63e`. Astra GPT-6.2 HIGH menjalankan semakan bebas statistik dan basin, dan pengiraan penting berikut diulang secara setempat. G4-0 beku pada `6812c81`, kod `9fdb51d`; semakan ini tidak menjalankan G4-0. Tiada SemCor, holdout, PW-EVAL atau sebarang kunci `eval_*` dibuka; tiada training, cloud atau hardware. Hanya laporan ini ditulis.

[Inferens] **Verdict kekal BAIKI DAHULU.** Markah **kesediaan reka bentuk G4-0 kekal 5.0/10**, bukan ukuran prestasi model. Penilaian kendiri kualiti kritik terdahulu ialah **7.5/10 secara subjektif**, bukan skor eksperimen: tiga dapatan teras dapat dihasilkan semula, tetapi anggaran masa aku tidak memisahkan cold-start dan beberapa rumusan tentang pooling dan kepastian verdict perlu diperjelas.

## 1. Semakan semula tiga dakwaan

[Ukur] Semua arahan Python di bawah dijalankan dari `projects/word-energy`, selepas `$env:JAX_PLATFORMS='cpu'`, menggunakan `.venv/Scripts/python`. Tiada fail data diperlukan.

```powershell
@'
import numpy as np
from scipy.stats import beta
from scripts.run_g4_0 import zstar_test, decide_g4_0, SEEDS, CHECKS
x = np.zeros((32,100))
a = zstar_test(x, .01)
p = .99**32 * .998**3168
m = {f'{s}_{t}': {'delta': 1., 'eps': -1.} for s in SEEDS for t in CHECKS}
print('B1', {k:a[k] for k in ('p','z','lam','ess','mix_ok')}, p, p/44, 1e8*p/44)
cp = beta.ppf(.95,21,100000000-20)
print('B2', cp, 72000*cp)
print('B3', decide_g4_0(True,10**8,float('nan'),m))
'@ | .venv/Scripts/python -
```

[Ukur] **B1:** output `p=1.305431621e−8`, `z=−5.685352436`, `lam=32`, `ess=3200`, `mix_ok=True`; kebarangkalian semua sifar `.0012760891777`, pooled `2.900202677e−5` dan jangkaan `2900.2027` penolakan daripada dua sel cermin dalam `10^8` ujian. `scripts/run_g4_0.py:31`–`38`, `:44`–`50`, `:68` ialah sumber pelaksanaan.

[Inferens] Pembetulan penting: **satu** sel `.01/.8` menyumbang `.001276089/88` secara unconditional, kerana stress grid dipilih dengan kebarangkalian 1/2; **dua** sel simetri `.01/.8` dan `.99/.8` bersama menyumbang `.001276089/44`. Kiraan lama akhir 2,900 betul, tetapi pemberatnya perlu diterangkan begitu. Ia ialah **jangkaan bawah**, bukannya jaminan logik bahawa setiap realisasi pasti melebihi 20: penolakan 20 atau kurang tidak mustahil secara matematik, walaupun amat tidak mungkin di bawah generator beku. Ia bukan hasil run G4-0 atau bukti bias sampler sebenar.

[Ukur] **B2:** CP upper one-sided 95% untuk 20/100,000,000 ialah `2.906201753e−7`; darab 72,000 ialah `.02092465`. Angka `.0144` ialah darab anggaran titik `20/N`, bukan had keyakinan statistik (`SENSE_MECHANISM_GATE_PROTOCOL.md:3951`).

[Ukur] **B3:** dengan kedua-dua `rejections=NaN` dan semua sembilan `eps=-1`, `decide_g4_0` mengembalikan `g4_0_pass` (`scripts/run_g4_0.py:128`–`132`). Eksperimen ini menguji kombinasi dua input tidak sah; ia tidak mendakwa data run sebenar mengandungi kedua-duanya.

## 2. Ukuran masa — pembetulan kepada kritik sendiri

[Ukur] Ujian asal menggunakan r daripada **stress grid sahaja**, `rho` daripada empat nilai, `seed=4`, dan timer selepas mengimport `run_g4_0` tetapi **sebelum panggilan pertama** `zstar_test`; fungsi itu melakukan import lazy `scipy.stats` dan `scripts.run_r5b_pt` (`scripts/run_g4_0.py:26`–`28`). Ukuran 4.73 s per 1,000 yang aku catat ialah ukuran cold ini, bukan masa steady-state. Ia tidak memasukkan permulaan proses Python sebelum `t=time.perf_counter()`, tetapi memasukkan import dependency pada panggilan pertama. Ia juga mengandungi kos `binomtest`, penjanaan dan rule, yang tidak diasingkan dalam angka asal.

[Ukur] Replikasi yang memisahkan fasa, pada laptop ini dan satu proses, menggunakan arahan berikut:

```powershell
$env:JAX_PLATFORMS='cpu'
@'
import numpy as np,time
from scripts.run_g4_0 import markov_chains,zstar_test,STRESS_R,RHOS
g=np.random.default_rng(4); r=g.choice(STRESS_R,1000); rho=g.choice(RHOS,1000)
t=time.perf_counter(); x=markov_chains(g,r,rho); tg=time.perf_counter()
[zstar_test(x[i],float(r[i])) for i in range(1000)]
print('cold generation',tg-t,'cold rule',time.perf_counter()-tg)
for rep in range(3):
 t=time.perf_counter(); x=markov_chains(g,r,rho); tg=time.perf_counter()
 out=[zstar_test(x[i],float(r[i])) for i in range(1000)]
 print('warm',rep,'generation',tg-t,'rule',time.perf_counter()-tg,
       'binomial',sum(a['mode']=='binomial' for a in out))
'@ | .venv/Scripts/python -
```

[Ukur] Pada run berasingan, cold generation `.194 s` dan cold rule `5.943 s`; run selepas panggilan pertama berasingan memberi generation `.028–.040 s` dan rule `.553–.892 s` bagi 1,000, dengan kira-kira 666–674 ujian binomial. Oleh itu **kedua-dua 4.73 s dan 0.41 s boleh berlaku di bawah keadaan berbeza**, tetapi 4.73 s bukan throughput warm dan tidak patut digunakan untuk mendakwa 12 jam.

[Inferens] Ekstrapolasi ideal berdasarkan warm stress-only `.584–.931 s/1000`, `10^8` dan 11 pekerja ialah kira-kira **1.47–2.35 jam untuk kernel itu**, andaian scaling linear sempurna. Ukuran pengarang `.41 s/1000` akan memberi kira-kira **1.04 jam ideal**. Campuran sebenar melibatkan 50% oracle P48, kos memori/proses, scheduling, startup, penulisan chunk, power dan trajectory; tiada run 11 pekerja atau run penuh di sini. **Masa dinding sebenar belum diukur**; aku menarik balik kesimpulan lama bahawa 12 jam ialah anggaran yang sesuai.

## 3. Rubrik G4-0 selepas pembetulan

| Komponen | Skor dikekalkan | Semakan |
|---|---:|---|
| Pengukuran/FWER | 0.75/3 | B1 dan B2 disahkan; contoh ialah jangkaan null, bukan verdict deterministik. |
| Fail-closed/provenance | 0.50/2 | B3 disahkan; identiti chunk dan stage belum dikuatkuasakan (`run_g4_0.py:60`–`75`, `:128`–`149`, `:168`–`171`). |
| Fidelity/hipotesis | 0.75/1.5 | Tiga seed dan IID berguna; margin tiga kali median belum membuktikan kuasa bias kecil (`protocol:3956`–`3961`). |
| Data/skop | 1.25/1.5 | Allowlist dan larangan G4-1 jelas; FIT-dev digunakan untuk kalibrasi (`protocol:3936`, `:3960`). |
| Operasi/rekod | 0.75/1 | Potongan kekal kerana pengesahan resume/chunk belum cukup, **bukan** dakwaan masa 12 jam. |
| Sampler/G4-1 | 1/1 | Keputusan berasingan dan tidak dibenarkan oleh G4-0 adalah jelas. |
| **Jumlah** | **5.0/10** | Tiga blocker masih terbuka. |

[Inferens] Penilaian ini bukan kalibrasi objektif yang unik; skor tidak berubah semata-mata kerana anggaran runtime ditarik balik, sebab potongan operasi yang dinyatakan ialah provenance dan resume. Kritik lama juga terlalu ringkas apabila mengatakan pooled CP tidak sah: bagi draw **i.i.d. daripada campuran rawak yang benar-benar sama**, CP sah untuk **kadar purata campuran itu**. Ia tidak membuktikan had setiap stratum atau trajektori adaptif yang mempunyai campuran lain.

## 4. Kritik 50a: `unresolvable`, basin dan kesan gradient

[Inferens] Kelas `unresolvable` untuk trace degenerat atau <5 bacaan minoriti lebih jujur daripada `mix_ok`, tetapi had pecahan sahaja boleh menyembunyikan satu posterior yang penting. Ia tidak boleh dikira sebagai pass, dibuang daripada penyebut, atau membenarkan update secara automatik. Freeze sebab, denominator, had bilangan dan apa berlaku apabila had dilanggar, bagi setiap stratum, seed dan minibatch.

[Ukur] Masalah lebih mendalam: `TERRA_P41_REVIEW.md:11` merekodkan T1 E seed 0 langsung tidak melawat basin B, tetapi kedua-dua nilai `h` masih muncul, `mean=.381125` berbanding oracle `.40918`, R-hat `1.00025` dan ESS `32000`. Jadi peraturan kiraan <5 nilai minoriti **boleh terlepas** basin daun yang tidak dilawati. `ISING_B_RESULTS.md:2259`–`2266` merekod kadar lintasan basin sangat rendah dalam P41; P43 menambah cluster flip. Bacaan h yang tidak degenerat bukan bukti basin dalaman bercampur.

[Ukur] Pada θ tetap, surrogate kod `scripts/run_p38.py:80`, `:96`–`115` berbentuk `Σ_i c_i[r_i f_i(+)+(1−r_i)f_i(−)]`. Oleh itu jika sensitiviti `v_i=∇θ(f_i(+)−f_i(−))`, perbezaan gradien untuk set U ialah `Δg_U=Σ_{i∈U} c_i(r̂_i−r_i)v_i`.

[Inferens] Syarat konservatif yang boleh dibekukan ialah `Σ_{i∈U}|c_i|·b_i·||v_i|| ≤ B_grad`, untuk setiap minibatch, dengan `b_i ≥ |r̂_i−r_i|` yang sah bagi setiap baris dan `B_grad` margin praktikal ditetapkan **sebelum** melihat run. Di fixture oracle tersedia, `b_i=|r̂_i−r_i|` boleh dikira tepat untuk output itu; tanpa oracle atau confidence bound sah, trace semua sama boleh memberi ralat besar dan had paling buruk sahaja mungkin terlampau longgar. Gunakan juga bound unjuran arah yang relevan, bukan satu nilai purata; periksa pengumpulan lebih seed/langkah. Meluluskan bound gradien satu langkah **tidak** membuktikan trajectory Adam atau makna semantik terpelihara.

[Inferens] Jangan menggugurkan baris U dan meneruskan seolah-olah tepat: sama ada hentikan update, gunakan pengiraan exact/alternatif yang dipradaftar dan dibenarkan, atau label run inconclusive. Selain itu bekukan kawalan basin/occupancy dan pertukaran untuk kes P41 sejenis, termasuk kawalan negatif sampler yang sengaja tidak bercampur, agar kaedah diuji terhadap false pass.

## 5. CP, strata dan model null

[Ukur] Arahan di bawah mengira pembetulan untuk cadangan 50a:

```powershell
@'
from scipy.stats import beta, binom
n=100000000
for k in (7,8):
 u=beta.ppf(.95,k+1,n-k)
 print(k,u,72000*u)
print('pass_at_5e-8', binom.cdf(7,n,5e-8))
'@ | .venv/Scripts/python -
```

[Ukur] Untuk 7, had CP ialah **`1.314811339e−7`** dan darab 72,000 ialah **`.00946664`**; angka cadangan `1.26e−7/.0091` tidak tepat. Untuk 8, upper ialah `1.443464926e−7` dan darab 72,000 `.01039295`; jadi `≤7` memenuhi sasaran `.01` pada taraf one-sided 95% **bagi satu kadar binomial yang benar-benar sama dan sah untuk semua ujian**. Jika kadar sebenar `5e−8`, peluang lulus `≤7` kira-kira `.8666`; ini bukan power terhadap alternatif tidak ditentukan.

[Inferens] Bagi mixture rawak i.i.d. yang sama seperti penjanaan null, CP pooled sah untuk **kadar mixture**. Ia tidak menjamin setiap stratum `r×ρ`, setiap θ atau keluarga adaptif; gating per stratum dengan upper bound serentak atau sampul exposure yang dibekukan `Σ_s m_s U_s ≤ .01` lebih relevan. Perlu kawal keyakinan bersama semua strata, sampel jarang dan class `unresolvable`; menjalankan 44 CP 95% berasingan tidak memberi keyakinan bersama 95%. Dengan kira-kira `10^8/44` sampel per sel, bahkan sifar false positives menghasilkan simultaneous upper yang masih jauh di atas `.01/72000`; tuntutan per-cell ketat memerlukan lebih banyak sampel atau model/bukti lain. Freeze computational feasibility sebelum run.

[Inferens] Penjana Markov dua-state ialah stress model, bukan bukti kesamaan output PT+CF: ia tidak mewakili secara umum banyak skala autocorrelation, pertukaran suhu, awal tidak stasioner, basin daun tersembunyi atau pergantungan merentas posterior. Untuk rantai tak terhingga, `ρ=(0,.3,.6,.8)` memberi `τ=(1,1.857,4,9)`; dengan `n=100`, faktor varians finite ialah `1+2 Σ_{k=1}^{99}(1−k/100)ρ^k`, lebih kurang `(1,1.845,3.925,8.60)`. `ρ=.6/.8` ialah stress relatif kepada julat kecil yang dilaporkan, bukan mustahil atau boleh dibuang.

[Ukur] Pembetulan konteks: **τ≤2.8 ialah P44**, bukan angka P48 (`ISING_B_RESULTS.md:2377`, `:2408`–`2409`). P48 melaporkan min ESS 1,035 untuk 3,200 sampel bukan-degenerate, bersamaan max τ anggaran kira-kira `3.09` (`:2497`). Ini ukuran fixture, bukan had terjamin bagi G4 atau bukti autocorrelation AR(1).

[Inferens] `40 power cells` dengan dua arah memerlukan definisi: contohnya 40 kombinasi asas × dua subujian tanda, dan rekod sebenar sel yang sah. Anjakan mutlak `.02` tidak sah ke kedua-dua arah untuk `r=.01/.99`; jangan clip senyap seperti `run_g4_0.py:83`. Bekukan anjakan logit atau exclusion sah, arah, seed dan kaedah pengiraan kuasa, termasuk `unresolvable` sebagai tidak dikesan apabila menilai power operasional. Pilih sasaran dan exposure sebelum memeriksa hasil.

## 6. Lean 4

[Lean] Semakan pada persekitaran projek, Lean `4.36.0`; tiada fail baharu ditulis. Dari `theory/`, arahan PowerShell berikut lulus **exit 0**:

```powershell
@'
import Mathlib.Tactic.NormNum
theorem g40a_union_if_bound : (72000 : ℚ) * (132 / 1000000000) < 1 / 100 := by norm_num
#print axioms g40a_union_if_bound
'@ | lake env lean --stdin
```

[Lean] Output aksiom `[propext, Classical.choice, Quot.sound]`; tiada `sorryAx`. Pernyataan ialah jika setiap daripada paling 72,000 ujian mempunyai had marginal ≤ `1.32e−7`, hasil darabnya di bawah `.01`. Lean di sini menyemak hanya aritmetik; **tidak** membuktikan CP, upper `1.314811339e−7`, kesahan marginal seragam, union bound probabilistik, sampler atau kesahihan kod. CP dihitung secara numerik di atas.

## Satu tindakan seterusnya

[Inferens] Sediakan **satu draf Pindaan 50a prospektif untuk review sebelum simulasi**, yang membekukan jadual `pass/fail/unresolvable`, kawalan basin P41 dan budget gradien setiap minibatch, keluarga/strata serta kaedah keyakinan serentak, sel kuasa dua arah dan pemeriksaan fail-closed; jangan mengubah Pindaan 50 atau memulakan run berdasarkan laporan ini.
