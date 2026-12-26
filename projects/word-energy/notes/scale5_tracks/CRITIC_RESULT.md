# Kritik hasil sim9_v1 dan langkah seterusnya (27 Disember 2026)
Pengkritik: Claude Opus 5.6. Simulator sahaja, bukan chip. `judge9.py` tidak dijalankan semula dan tiada jadual baharu diskor pada sembilan set. Probe memakai DEV dan persetujuan dengan guru sahaja, momen tepat, di laptop. Kod dan log: `.tmp/tracks6/critic/`.
**Keputusan.** Hasil ini sah; saya tidak menemui pepijat yang membalikkan mana-mana gate. Rantai membantu resipi ini (G1a), tetapi satu lookup di host memberi hasil **lebih baik** (G1b), jadi "coupling hub diperlukan" ditolak untuk peraturan pooled. Kehilangan student terutamanya datang daripada resipi: sasaran terlalu tajam dan langkah latihan terlalu kecil. Resipi itu dipilih pada DEV yang tidak menyusun model seperti sembilan set.

**Istilah.** *Persetujuan guru* = Spearman antara cosine student dan cosine guru pada pasangan DEV, tanpa skor manusia. *r10* = pertindihan 10 jiran terdekat dengan guru pada pasangan yang tidak dilatih. *rho* = Spearman dengan guru pada pasangan yang sama jenis. *Lookup (LUT)* = jadual satu input di host yang menggantikan rantai. *Centred* = purata vektor ditolak dahulu.
## 1. Semakan gate (`result.json`, `PROTOCOL.md`)
| Gate | Bacaan yang betul |
|---|---|
| G0 | Lulus: MEN .83 (J = 0) dan −1.44 (dikocok) |
| G1a | Lulus: +3.61 [1.71, 6.05]; seed spin terendah 67.06 > seed lawan tertinggi 64.43 |
| G1b | **Gagal, dan arahnya terbalik**: −1.88 [−3.39, −.78]. Rantai lebih rendah pada 9/9 set, 5 kalah CI |
| G2 | Lulus: .997 [.98, 1.02] |
| L1 | Gagal: 7/9 atas Word2Vec tempatan (MC −1.4, YP −.6, kedua-duanya seri CI); 9/9 atas titik Gaussian |
| L2 | Tidak dapat ditentukan: −2.15 [−4.56, .16] lawan v4 centred |
| L3 | Gagal. **3/9 ialah kiraan lawan v4 terbitan.** Peraturan beku memakai versi lebih kuat: **1/9 atas v4** (SimLex) dan 4/9 atas Google News |

Lookup tepat, Word2Vec pasangan sama dan PCA-96 semuanya melepasi Word2Vec tempatan pada 9/9. Atas v4 yang lebih kuat: 5/9, 5/9 dan 7/9; guru 8/9.
## 2. Kritik eksperimen
**Kebocoran, tanda, sampel [diukur].** Pasangan sembilan set dan DEV dilarang daripada latihan. Tanpa pasangan Qwen, spin 67.04 dan v4 centred 68.99, jadi susunan sama. THRML sepadan dengan momen tepat, jadi noise sampel bukan punca.

**Readout [diukur, DEV, seed 0].** Cosine field, cosine tanh(field) dan skor asli log R memberi 53.98 / 53.80 / 54.55. Readout bukan punca utama.

**G1a adil untuk resipi, tidak untuk "kesan coupling".**
- Kawalan K = 0 ditala pada V 5,000 dan 4.67M pasangan sahaja, dan tidak ditala semula pada V 30,168 dan 28M. Track B sudah memberi amaran ini.
- Pada saiz akhir kawalan itu tepu: 67% field mempunyai |tanh| > .9, lawan 35% bagi spin dan 30% bagi lookup.
- G1a menukar K, lr, s, separuh dan siling serentak. Ia membandingkan dua resipi, bukan satu pemboleh ubah.
- Siling .5 bukan helah: satu wheel tanpa rantai tidak boleh melepasi P = .52 (bahagian 6). Siling itu juga memampatkan sasaran kepada 0–4.

**Kenapa DEV +1.3 tetapi sembilan set +3.6?**
1. Kedua-duanya serasi secara statistik. DEV tepat +1.28 [−.55, 3.23]; THRML +1.63 [−.13, 3.47].
2. MC (30 pasangan) menyumbang +9.8. Tanpa MC, G1a = +2.84. Tiada set lain mengubahnya lebih daripada .5.
3. DEV manusia kurang peka. Pada pasangan DEV yang sama, persetujuan guru menunjukkan rantai − tanpa rantai = **+6.6 [4.9, 8.6]**.

**DEV memilih resipi yang salah [diukur, post hoc].** Korelasi dengan purata sembilan set:
| Ukuran | 7 lengan student | + PCA dan guru |
|---|---|---|
| DEV manusia, purata | +.65 | −.32 |
| MTurk-287 | −.16 | −.73 |
| SimVerb-dev | +.86 | +.80 |
| r10 | +.98 | +.74 |
| Persetujuan guru, MTurk / SimVerb | +.98 / +.99 | +.91 / +.94 |

PCA-96 ialah yang terendah pada DEV (51.1) tetapi 71.96 pada sembilan set. Track D menolak calon s 1.2 yang lebih setia kepada guru kerana DEV seri. Had: lengan ini tidak bebas, dan jadual ini memakai skor sembilan set yang sudah dibuka. Ini hipotesis yang mesti didedahkan, bukan bukti.

**Isu kecil.** J = 0 dan guru dikocok berkongsi mula rawak seed 0 (korelasi dengan mula .54 dan .10), maka skor WordSim-S 21 dan 17 bukan dua bukti bebas. Kedua-duanya memakai 4.67M pasangan, bukan 28M. "28M" bermakna 27.8M dicabut dan 25.0M dilatih.
## 3. Kritik hipotesis
| Dakwaan | Status |
|---|---|
| Sampel THRML boleh menggantikan momen tepat | Disokong (G2), simulator sahaja |
| Student memindahkan sebahagian besar guru | Disokong: 67.6 daripada 73.0 |
| Rantai lebih baik daripada tiada rantai dalam resipi ini | Disokong (G1a), dengan had penalaan di atas |
| Coupling **hub** diperlukan | **Ditolak** untuk peraturan pooled (G1b) |
| Coupling **J dalam wheel** diperlukan | Tidak diuji secara bermakna: J = 0 menjadikan on = off, jadi gagal secara algebra |
| Spin lebih baik daripada Word2Vec pada pasangan sama | Ditolak: −2.43 [−4.07, −.96] |
| Lookup setanding di chip, atau lebih tahan noise | Belum diuji; lookup hanya ada sebagai momen tepat |

**Tafsiran.** Dalam peraturan pooled, rantai mempengaruhi update melalui **satu nombor** bagi setiap pasangan. Kerjanya ialah menguatkan bukti yang lemah, dan fungsi satu input boleh melakukannya. Rantai juga memberi spektrum lebih sempit (participation 32, lookup 48, Word2Vec 73) dan vektor purata lebih besar (7% lawan 1%).
Hipotesis pesaing terkecil: coupling hub hanya berguna jika hub membawa maklumat **berbeza** yang tidak boleh diringkaskan kepada satu purata.
## 4. Kenapa student hilang mata?
Kehilangan guru → PCA-96 hanya 1.1, jadi D = 96 bukan had utama. PCA-96 → spin ialah 4.4, dan YP sahaja −14.

**Probe V ≈ 5,000, 4.67M pasangan, seed 0, momen tepat**
| Perubahan pada spin | rho | r10 | Kesan |
|---|---|---|---|
| lalai (s .7, lr .4) | .441 | .576 | – |
| sasaran tanpa pembundaran | .443 | .580 | tiada |
| purata jadual 30% terakhir | .439 | .576 | tiada |
| 2× pasangan | .473 | .607 | sederhana |
| s 1.2 | .480 | .585 | sederhana |
| **s 1.2, lr .8** | **.510** | **.600** | **besar** |
| s 1.2, lr .8, 2× pasangan | .548 | .623 | terbesar |
| mula daripada PCA (diagnosis sahaja), s .7 | .528 | .619 | jatuh daripada .791 / .681 |
| mula daripada PCA, s 1.2, lr .8 | .599 | .644 | jatuh lebih sedikit |
| PCA-96 | .791 | .681 | – |

Bermula di PCA pun, latihan s .7 menjauhkan jadual daripada guru. Jadi objektif itu sendiri ialah sebahagian besar kehilangan; bakinya latihan yang belum cukup. Dengan b 2, s .7, sasaran hampir 0 bagi pasangan rawak dan hampir 1 bagi jiran dekat, jadi susunan di tengah hilang [inferens].

**Disahkan pada V 30,168, 28M, seed 0, momen tepat**
| Lengan | r10 | Persetujuan guru MTurk / SimVerb | DEV manusia |
|---|---|---|---|
| spin beku (s .7, lr .4) | .516 | 77.2 / 82.6 | 53.98 |
| **spin s 1.2, lr .8** | **.588** | **82.0 / 86.3** | **55.83** |
| lookup s 1.2, lr .8 | .589 | 82.6 / 86.9 | 56.62 |
| Word2Vec beku / s 1.2, lr .5 | .575 / .591 | 80.8, 86.7 / 83.1, 89.2 | 52.62 / 52.35 |

- Spin baharu − spin beku: persetujuan guru +4.2 [2.7, 6.0]; DEV manusia +1.85 [−.24, 3.89].
- Spin baharu − lookup baharu: persetujuan guru −.6 [−1.8, .6]. Jurang G1b mengecil daripada −2.1 [−3.0, −1.3], tetapi rantai masih tidak menang.
- Kesan s dan lr tidak diasingkan pada V 30,168. Satu seed sahaja.
## 5. Langkah seterusnya
**SATU tindakan (percuma, laptop, kira-kira 45 minit): bekukan kriteria baharu, kemudian sahkan resipi s 1.2, lr .8 pada V 30,168 dengan seed 1, 2, 3** bagi spin, lookup, K = 0 (ditala semula pada saiz ini) dan Word2Vec (bajet sama). Kriteria utama: persetujuan guru pada pasangan DEV; syarat kedua: DEV manusia tidak turun lebih 1 mata.
- **Teruskan** jika spin baharu − spin beku ≥ +2 dengan CI > 0 pada setiap seed. Jika gagal, tutup laluan ini dan terbitkan hasil sekarang.
- Jika lulus, minta kelulusan untuk 3 run THRML (2,484 s setiap satu, kira-kira USD .46; jumlah USD 1.4; baki had fasa kira-kira USD 2.8).

**Probe selari, ikut kedudukan (V 5,000, momen tepat, percuma)**
| # | Probe | Hentikan jika |
|---|---|---|
| 1 | 2× pasangan atau lr lebih besar dengan s 1.2 | persetujuan guru naik < 1 mata |
| 2 | Lookup dan rantai dengan noise kiraan sebenar: adakah rantai lebih tahan noise? | rantai − lookup ≤ 0 pada 3 seed: gugurkan dakwaan rantai |
| 3 | Dua atau empat kumpulan hub dengan ralat berasingan | tidak melebihi lookup satu purata sebanyak 1 mata |
| 4 | Sasaran bergred untuk kata kerja (YP) | persetujuan SimVerb naik < 1 mata |

**Kebarangkalian jujur [pertimbangan, bukan kiraan]**
| Hasil resipi baharu | Anggaran |
|---|---|
| 9/9 atas v4 yang lebih kuat | **1–2%**; guru sendiri hanya 8/9 (Rel-122 68.13 lawan 68.79) |
| Purata, titik > 69.76 | kira-kira 45% |
| Purata, CI > 0 atas v4 | kira-kira 5% |
| L1 (9/9 atas Word2Vec tempatan dan Gaussian) | kira-kira 60% |

**Matlamat perlu dinyatakan semula.** "Menang semua sembilan" menguji guru dan nasib MC, bukan spin. Cadangan: (a) L1 9/9; (b) purata tidak lebih 1 mata di bawah v4, dengan CI; (c) spin mengekalkan ≥ 95% skor guru; (d) rantai − lookup > 0 sebelum sebarang dakwaan coupling. Menang 9/9 atas v4 memerlukan guru lebih kuat dahulu.

**Skor kedua.** Sembilan set sudah dibuka dan resipi baharu dipilih selepas melihatnya. Jika diskor lagi: protokol dan lock baharu, satu kali, dilabel "pandangan kedua, exploratory", kedua-dua hasil diterbitkan bersebelahan, tiada pemilihan antara dua. Lebih baik: jadikan `final_simverb`, `final_mturk771` dan `final_rw` (2,079 / 544 / 1,156 pasangan) hakim utama. Set itu sudah dipakai untuk v4 dan v5 tetapi belum untuk student ini. Ia memerlukan **izin pengguna**, dan pasangannya mesti dilarang daripada latihan dahulu.
## 6. Lean
`PooledLut.lean` (sha256 `116d8c6b…`), projek `theory/`, Lean v4.36.0, Mathlib `fc4f59e5`, `lake env lean`: exit 0, tiada `sorry`; axiom `propext`, `Classical.choice`, `Quot.sound` sahaja.
- `lut_eq_chain_of_equal_evidence`: bukti sama pada semua hub → lookup = rantai.
- `pooled_diff`: dengan arah on − off yang sama, dua update pooled berbeza hanya melalui satu skalar.
- `lut_ne_chain_in_general`: kesamaan tidak berlaku bagi setiap fungsi respons; contohnya buatan, bukan rantai Ising.
- `no_chain_ceiling`: P(hub) < (1+τ)³/((1+τ)³+5), iaitu .52 pada J = 1.
Ini tentang nombor nyata. Ia tidak membuktikan latihan, sampling, pembundaran, kod atau chip.
