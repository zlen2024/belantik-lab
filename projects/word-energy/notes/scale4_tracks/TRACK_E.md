# Track E: apakah takrif "lembah" yang boleh gagal?

26 Disember 2026. Tenaga tepat (CPU) kecuali Gibbs; simulator, bukan chip. Tiada latihan. Jadual: distilled sampel seed 0 (satu seed sahaja).
Panel: DEV `probe3.py`, 150 pseudo-word, 1,179 kemunculan. Semakan: SENSE AUC field ORACLE = .641, sama dengan pelan.
K = 1.25 dan konteks ×3 dipilih oleh pelan **pada data yang sama**; Track E tidak menala apa-apa. Selang = bootstrap 95% atas pasangan.
**ORACLE** = wheel dibahagi dengan tangan menggunakan identiti benar.

## 1. Keputusan
1. **C6 dalam draf pelan tidak boleh lulus. Ia salah takrif, bukan model yang lemah.** Atas 48 spin t, landscape ladder mempunyai **satu** minimum, dan ayat tidak boleh menggerakkannya.
2. Takrif yang boleh lulus *dan* gagal: **lembah perkataan** (§3). Field ORACLE lulus; jadual sekarang gagal.
3. **Perkataan sebenar, jadual sekarang: 0/12 betul bagi kedua-dua ayat.** Perkataan lembah terendah berubah dalam 1/12 sahaja. Penambahan vector: 3/12.
4. Kira-kira 80% (ORACLE) hingga 87% (purata) kesan ayat pada E(t) ialah tilt.

## 2. Mengapa lembah atas t mustahil [Bukti]
    −E_{w|c}(t) = log Z_K(u(t)) − pemalar,  u(d_b) = f + Σ log(1 + tanh J tanh h_i t_i),  ∂log Z/∂u(d_b) = P(d_b = +1) > 0
Menukar t_i kepada sign(h_i) sentiasa menurunkan E. Jadi t* = sign(h_w) ialah satu-satunya minimum tempatan bagi **setiap** ayat, K dan M. Hub dikongsi dan landscape lama `landscape_v1` mempunyai sifat yang sama. Belum disemak dengan Lean.
[Ukur] Descent dari 16 permulaan tetap: keadaan akhir = sign(h_w), kecuali pada spin dengan h_i = 0 tepat (arah rata, 0.7–1.3% kemunculan). Ayat, konteks dikocok, tanpa konteks dan K = 0 memberi minimum yang sama.
Penambahan vector *boleh* menggerakkan minimum ini (purata 3.4 daripada 48 spin). Jangan gunakan takrif spin untuk mendakwa kelebihan ladder.

## 3. Tiga takrif
| Takrif | Keadaan dan langkah | Multi-valley? | Boleh gagal? |
|---|---|---|---|
| Spin | 48 spin t, flip satu spin | tidak, satu sahaja | **tidak** (sentiasa gagal) |
| Hub | 32 hub, t dan s dijumlahkan keluar; lembah = wheel yang hidup | ya: 25 minimum (ayat), 2 (tanpa konteks), 1 (K = 0) | ya |
| **Perkataan** | 5,000 perkataan, E(v) = −S(v\|w,c); langkah ke 10 jiran guru terdekat | ya: 154 lembah, 22 menarik ≥ 1% permulaan | ya |

Nama lembah = calon terdekat antara 30 calon panel. Perkataan konteks sendiri, A dan B dibuang daripada graf.
**Beza** = P(makna benar) − P(makna lain); 0 = tiada maklumat, julat −1 hingga 1.
**SWITCH** = kedua-dua makna pasangan betul; model buta konteks mendapat 0.

### Lembah perkataan terendah [Ukur, tepat]
| Field | Kaedah | benar / lain / konteks | Beza, ayat | Beza, dikocok | Ayat − dikocok |
|---|---|---|---|---|---|
| **ORACLE** | **ladder K = 1.25** | .649 / .313 / .038 | **+.335** | −.012 | **+.347 [.275, .419]** |
| | hub dikongsi K = 0 | .558 / .334 / .108 | +.224 | −.026 | +.250 [.185, .320] |
| | penambahan λ = .25 | .493 / .378 / .129 | +.115 | −.011 | +.126 [.068, .190] |
| | ladder tanpa konteks | .493 / .487 / .020 | +.007 | – | – |
| Purata | ladder K = 1.25 | .483 / .477 / .041 | +.007 | −.016 | +.023 [.003, .047] |
| | hub dikongsi K = 0 | .475 / .466 / .059 | +.010 | −.010 | +.020 [−.019, .063] |
| | **penambahan λ = .25** | .505 / .428 / .067 | **+.077** | −.033 | **+.110 [.058, .163]** |

- ORACLE: ladder − hub dikongsi +.110 [.068, .154]; ladder − penambahan +.220 [.171, .270].
- Purata: ladder − penambahan **−.070 [−.112, −.025]**: ladder kalah pada jadual sekarang.
- K = 0 pada ladder: S dengan ayat dan tanpa ayat sama tepat (beza 0.0).
- SWITCH ladder: ORACLE .378 (dikocok .186, tanpa konteks 0); purata .022 (dikocok .023).
- Bahagian permulaan yang jatuh ke lembah makna benar berubah kurang: ORACLE +.133 [.106, .161]; purata +.004 [−.001, .009].
- Minimum terendah ialah skor top-1 dan **tidak bergantung pada k**. Bilangan lembah bergantung pada k: 489 / 154 / 43 bagi k = 5 / 10 / 20. Jangan jadikan bilangan itu dakwaan.

### Lembah hub dan Gibbs [Ukur]
- Keadaan hub paling rendah hampir selalu **semua hub calon mati** (99% ORACLE), jadi ia tiada nama. Takrif asal ini gagal: +.006 [−.000, .013].
- Lembah terendah dengan sekurang-kurangnya satu hub calon hidup (**ditambah selepas melihat keputusan pertama**): ORACLE +.223, 20 kocokan purata −.012 (SD .023, maksimum +.031). Purata: +.050, 20 kocokan −.008 (SD .028, maksimum +.046); lemah.
- Gibbs β = 1 (32 hub + t, 16 chain, 160 sweep), nama t mengikut calon terdekat: ORACLE ayat − dikocok hanya +.038 [.026, .049]; purata tiada kesan (−.010 lawan −.013). Satu sampel t sangat bising. P(hub hidup) purata .2070 lawan tepat .2068.

## 4. Tilt atau multi-valley?
| Field | SD perubahan E(t) oleh ayat | SD E(t) | Bukan tilt: median (persentil 90) |
|---|---|---|---|
| ORACLE | .272 | .482 | .198 (.285) |
| Purata | .214 | .400 | .128 (.199) |
| K = 0 | 0 (5e-15) | .519 (ORACLE) | – |

Diukur atas 400 t rawak seragam, regresi pada 48 spin. Jawapan jujur:
- Atas t: **satu lembah yang tidak bergerak**; ayat mengubah kecerunan dan kedalaman, bukan kedudukan.
- Atas hub: benar-benar multi-valley, dan coupling K menciptanya.
- Atas perkataan: banyak lembah kerana kosa kata ialah titik diskret pada graf jiran; ia wujud juga pada K = 0. Ayat menukar **yang mana terendah** (makna terendah berubah dalam 36% kes ORACLE, 4% kes purata).

## 5. Perkataan sebenar, jadual sekarang [Ukur]
12 perkataan, 24 ayat dan perkataan sauh ditulis dalam `prereg.json` **sebelum** sebarang output; hanya keahlian vocab disemak. Tujuh daripada arahan (semua ada dalam vocab) + star, court, note, charge, rock. Ayat direka oleh Track E.
| Kaedah | Lembah terendah berubah | Ayat betul (buta = 12/24) | Kedua-dua betul | Bahagian permulaan bergerak ke arah betul |
|---|---|---|---|---|
| ladder K = 1.25 ×3 | 1/12 | 12/24 | **0/12** | 9/12 (purata +.027) |
| ladder K = 0 | 0/12 | 12/24 | 0/12 | 0/12 |
| hub dikongsi K = 0 | 5/12 | 13/24 | 1/12 | 11/12 (+.087) |
| penambahan .25 | 7/12 | 15/24 | **3/12** (plant, charge, rock) | 12/12 (+.144) |

Lembah terendah ladder (sama bagi kedua-dua ayat): bank→banks, spring→autumn, bass→guitarist, plant→agriculture, light→blue, match→play, bar→plate, star→stars, note→noted, charge→responsibility, rock→blues. Satu-satunya perubahan: court, jury→courts, masih salah.
Isyarat lemah wujud: keutamaan kumpulan sauh bergerak ke arah betul bagi 10/12 (ladder), tetapi tidak cukup untuk menukar lembah.

## 6. Cadangan C6 baharu (gantikan sebelum beku)
**Amaran.** Syarat "had bawah > 0 lawan satu kocokan" hampir tidak menapis: jadual purata, yang tidak tahu makna (SENSE .505), **lulus** dengan +.023 [.003, .047]. Bootstrap tidak memasukkan hingar kocokan.
> **C6 lembah.** Lembah perkataan terendah atas vocab (perkataan itu dan perkataan konteks dibuang), dinamakan oleh calon terdekat. Lulus jika (a) Beza ayat − purata **5 kocokan** ≥ .10 dengan had bawah > 0, **dan** (b) SWITCH ayat − SWITCH dikocok ≥ .05. Laporkan hub dikongsi dan penambahan di sebelahnya. Lembah hub ialah diagnostik. Lembah spin dibuang.

Ambang .10 dan .05 ialah pertimbangan saya selepas melihat DEV ini: ORACLE mendapat .347 dan .192, purata .023 dan −.001. Nyatakan begitu dalam protokol.
**Ayat yang boleh didakwa jika lulus:** "ayat mengubah perkataan mana yang paling rendah tenaganya". **Tidak boleh:** "ayat memindahkan minimum landscape spin".

## 7. Rajah 2-D (draf)
`.tmp/tracks4/E/draft_two_sentences.png`. Dua baris (bank, jadual sekarang; pseudo-word pertama, ORACLE), tiga panel: ayat 1, ayat 2, beza.
- Satu satah dan satu skala warna bagi kedua-dua ayat. Paksi x = arah dari sauh makna 2 ke sauh makna 1. Latar = tenaga tepat pada satah.
- **Isi titik = tenaga perkataan itu dalam 48-D penuh**, jadi pembaca nampak apabila satah mengelirukan. Satah memuat 64–65% varians perkataan yang dilukis.
- Contoh ikut peraturan (bank ialah entri pertama prereg; pasangan pertama panel), bukan dipilih kerana cantik.
- Bacaan: `bank` kekal `banks`, hanya kedalaman berubah; `location/country` ORACLE berpindah dari `site` ke `nation`.
- Kelemahan: ★ ialah minimum *pada satah*, dan ★ baris 2 ayat 2 berada di tepi. Panel beza menolak purata titik. Lembah licin pada satah medan bukan lembah spin; kapsyen mesti berkata begitu.

## 8. Kod
`.tmp/tracks4/E/valley.py`: `valley(fields, contexts, K, words, nbr, ban)` → `spin`, `hub`, `hub_ground`, `S`, `word`. Contoh: `demo.py`. Field Track A/G boleh terus dimasukkan; konteks mesti sudah diskala (×3).
Ulang: `run1.py`, `run2.py`, `perms.py` (hujah `ORACLE` atau `average`), `real.py`, `fig.py`. Output dalam `*.log`. log Z padan dengan `rw.logZ` (2.4e-6).
**Baca `run2_*.log` dengan cermat:** baris "ladder K=0 context v none" membandingkan K = 0 dengan K = 1.25, jadi ia **bukan** kesan konteks. Kesan konteks pada K = 0 ialah sifar tepat.

## 9. Belum disahkan
Seed 1–2; field yang dilatih (A/G); bukti Lean; sampel THRML; hub dikongsi yang dilatih sendiri; ayat sebenar bagi perkataan sebenar; penalaan λ penambahan bagi metrik ini.
