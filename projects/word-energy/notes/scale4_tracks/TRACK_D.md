# Track D: lawan klasik murah tanpa label makna

26 Disember 2026. CPU, skor tepat (exact); tiada sampling THRML, tiada chip. Semua nombor [measured] kecuali dilabel.

## Verdict
1. **Lawan murah sangat kuat.** Dua vector setiap perkataan daripada k-means konteks (tanpa label) mencapai SENSE ~.70 dan M .75–.81. Penambahan vector terbaik hanya M .731.
2. **Fallback (host cari makna, spin pilih) mengalahkan penambahan pada jadual spin yang sama**, seri atau kalah kepada PCA-48 + konteks, **kalah** kepada dua vector, dan kalah tipis kepada gate host pada baris yang sama.
3. Dua vector tanpa label setanding atau lebih baik daripada ladder yang dibahagi tangan dengan identiti benar (ORACLE, M .753 pada panel ini).

## Kaedah
- Panel utama: DEV bersih Track C (100 pasangan, 3,200 kemunculan, 2,000 kemunculan latihan setiap pasangan). Pemuatan disahkan: rujukan Track C .7454 / .7561 dihasilkan semula tepat.
- **Pilihan tetapan:** λ, β, skala konteks dan skala field dipilih mengikut M pada separuh pasangan, diskor pada separuh lagi, kemudian ditukar. CI = bootstrap 95% atas pasangan. K-means: 3 seed; nombor ialah purata seed.
- **K-means:** k = 2, cosine, konteks dipurata ikut idf, purata global ditolak. Identiti benar hanya untuk ketulenan dan ORACLE.
- **Prototaip "centroid"** = purata konteks kluster. **"Fitted"** = peta linear (ridge, gaya à la carte) daripada purata konteks kepada vector jadual, dipelajari atas perkataan **luar panel**; cosine luar sampel .68 (PCA) / .65 (spin).
- **Dua keadaan maklumat, jangan dicampur:**
  - *Kemunculan sahaja*: vector pseudo-word dipelajari daripada `tok_train` sahaja. Setara dengan resipi yang bermula daripada field rawak.
  - *Purata diberi*: purata vector jadual A dan B diberikan (seperti baris "purata dua field" dalam pelan). Bukan label kemunculan, tetapi ia memakai kedua-dua vector asal.

## Jadual utama (panel C)
| Kaedah | Nombor/perkataan | SENSE | TOPIC | M [CI] |
|---|---|---|---|---|
| **Kemunculan sahaja** | | | | |
| PCA-48, tanpa konteks | 48 | .500 | .843 | .671 [.662, .680] |
| PCA-48 + konteks (λ dipilih = 0) | 48 | .500 | .843 | .671 [.662, .680] |
| Spin + konteks (λ dipilih = 0) | 48 | .500 | .766 | .633 [.622, .643] |
| PCA dua prototaip centroid, soft, kluster PCA-48 | 192 | .685 | .726 | .706 [.683, .729] |
| **PCA dua prototaip fitted, soft, kluster PCA-48** | 192 | .677 | .824 | **.751 [.730, .771]** |
| sama, hard | 192 | .701 | .765 | .733 [.711, .755] |
| sama, soft, kluster PCA-200 | 496 | .699 | .830 | **.764 [.743, .785]** |
| Spin dua prototaip fitted, soft, kluster PCA-48 | 192 | .680 | .753 | .717 [.695, .738] |
| Fallback: gate host dua blok | 48 | .617 | .736 | .677 [.660, .694] |
| **Fallback: ladder K = 1.25** | 48 | .599 | .739 | **.669 [.652, .687]** |
| Fallback: hub dikongsi K = 0 | 48 | .562 | .727 | .645 [.631, .659] |
| Fallback: ladder, konteks dikocok | 48 | .501 | .775 | .638 [.626, .649] |
| **Purata diberi** | | | | |
| PCA-48 + konteks (λ = .25) | 48 | .549 | .914 | .731 [.725, .738] |
| Spin + konteks (λ = .125) | 48 | .520 | .873 | .697 [.690, .703] |
| **PCA dua prototaip, soft, kluster PCA-48** | 192 | .680 | .918 | **.799 [.783, .815]** |
| sama, kluster PCA-200 | 496 | .701 | .918 | **.809 [.793, .825]** |
| Spin dua prototaip, soft, kluster PCA-48 | 192 | .678 | .859 | .769 [.752, .786] |
| Fallback: gate host dua blok | 48 | .607 | .857 | .732 [.720, .745] |
| **Fallback: ladder K = 1.25** | 48 | .595 | .855 | **.725 [.713, .738]** |
| Fallback: hub dikongsi K = 0 | 48 | .571 | .842 | .706 [.697, .716] |
| Fallback: ladder, konteks dikocok | 48 | .500 | .883 | .691 [.686, .697] |
| **ORACLE, bahagi tangan (field benar)** | | | | |
| ladder K = 1.25 / gate host / hub dikongsi | 48 | .611 / .655 / .578 | .895 / .844 / .860 | .753 / .749 / .719 |

192 = 2×48 prototaip + 2×48 centroid pemilih; 496 = 2×48 + 2×200. Fallback spin tidak menyimpan centroid. Jadual konteks dikongsi (V×48 atau V×200) dan peta 49×48 (masa latihan sahaja) tidak dikira.
SGNS dot product (triple (perkataan, petunjuk, sasaran) sama; jadual PCA-48 beku; 3,000 langkah × 4,096 triple; kemunculan sahaja): satu vector + konteks SENSE .530, TOPIC .582, M .556 [.543, .569]; dua vector SENSE **.707**, TOPIC .610, M .659 [.636, .682]. TOPIC rendah kerana ia belajar perkataan sekitar, bukan jiran guru.

Kawalan kluster rawak: SENSE .501 (kemunculan sahaja) dan .54 (purata diberi; datang daripada λ konteks, bukan kluster).

## Ketulenan kluster (panel C, 3 seed)
| Ruang konteks | Ketulenan | Ketulenan seimbang (.5 = rawak) | Persetujuan antara seed |
|---|---|---|---|
| Spin 48 | .62 | .62 | .98 |
| PCA-48 | .73 | .74 | .98 |
| PCA-200 | .75 | .76 | .95 |

Kelas majoriti sahaja memberi ketulenan .634, jadi gunakan angka seimbang. Kluster dalam ruang spin lemah. Pasangan condong (.65–.8): .72 lawan .76 bagi pasangan seimbang (PCA-48).
Kluster ORACLE (label benar) menaikkan M fitted daripada .751 ke .834, jadi mutu kluster ialah had yang besar.

## Fallback: beza berpasangan M (kluster PCA-48)
| Ladder fallback tolak ... | Kemunculan sahaja | Purata diberi |
|---|---|---|
| baris dua blok yang sama + konteks | **+.035 [+.022, +.050]** | **+.032 [+.022, +.041]** |
| spin + konteks (baris satu vector), maklumat setara | **+.036 [+.020, +.052]** | **+.029 [+.019, +.039]** |
| PCA-48 + konteks, purata diberi | −.062 [−.078, −.047] | −.006 [−.016, +.004] |
| hub dikongsi K = 0 (tidak dilatih) | +.024 [+.017, +.031] | +.019 [+.014, +.024] |
| **gate host dua blok, baris sama** | −.008 [−.013, −.003] | −.007 [−.011, −.003] |
| ladder konteks dikocok | +.031 [+.020, +.043] | +.034 [+.024, +.044] |
| spin dua vector penuh | −.048 [−.057, −.038] | −.043 [−.052, −.034] |
| PCA dua vector penuh | −.082 [−.095, −.069] | −.074 [−.083, −.064] |

- Rantai memang menambah berbanding hub dikongsi, tetapi perkara yang sama dibuat oleh gate host dua blok, lebih baik sedikit. Draf C4 (had bawah > −.01): **gagal dalam kedua-dua keadaan** (−.013 dan −.011), walaupun tipis.
- Seed 0–2 memberi M ladder .667–.672 dan .723–.727.

## Apa yang model coupled mesti kalahkan (panel C)
1. **Minimum, ingatan sama (48):** penambahan .697 (spin) dan **.731 (PCA-48)**; gate host dua blok k-means **.677 / .732** (kemunculan sahaja / purata diberi).
2. **Tuntutan "lebih baik daripada klasik tanpa label":** **.751–.764** (kemunculan sahaja) atau **.799–.809** (purata diberi), SENSE ~.68–.70, dengan ingatan 4–10×.
3. Ladder dibahagi tangan dengan field benar hanya .753. [inferred] Resipi yang cuma menemui dua blok dalam baris 48 yang sama tidak dijangka mengatasi (2); C7 hampir pasti dilaporkan sebagai kalah.
4. SENSE ≥ .58 (C1) dicapai oleh gate host k-means (.61); C1 lulus bukan bukti coupling.

Cadangan: tambah gate host k-means dan dua prototaip fitted kepada lengan wajib. Tajuk yang selamat jika fallback dipakai: "host menemui makna, rantai spin memilihnya, setanding gate host"; bukan "spin menemui makna".

## Panel lama (probe3, 150 pasangan) memberi urutan yang sama
PCA + konteks .743; PCA dua prototaip .769 (kemunculan sahaja), .817–.826 (purata diberi); ladder fallback .677 / .746; gate host .684 / .751; hub dikongsi .652 / .722.

## Had dan perkara belum disahkan
- Had pilihan: separuh DEV digunakan untuk memilih, tetapi keluarga kaedah dilihat pada seluruh DEV. TEST tidak dibuka.
- Hub dikongsi K = 0 di sini **tidak dilatih sendiri**; ini bukan ujian penuh C2.
- Calon datang daripada Google News; jadual kami `gnews+v3`. TOPIC memihak kepada kaedah berasaskan guru. v3 pernah melihat WikiText.
- Jadual spin: satu seed sampel sahaja (seed 0). K-means 3 seed. Kluster dan jadual lain tidak diuji.
- "Kemunculan sahaja" masih memakai jadual guru bagi perkataan lain dan peta yang dipelajari daripadanya.
- Dua makna, k = 2 diketahui terlebih dahulu. Bilangan makna sebenar, nisbah 90:10 dan polisemi sebenar belum diuji.
- Panel lama: latihan memakai nisbah semula jadi, maksimum 3,000 kemunculan setiap pasangan.

Fail: `.tmp/tracks4/D/{lib,prep,clus,rivals,gate,sgns,final}.py`; hasil panel C dalam `.tmp/tracks4/D/panelC/` (`all.npz`, `gate48.log`, `gate200.log`, `spin.log`). `PANEL=old` menjalankan panel lama.
