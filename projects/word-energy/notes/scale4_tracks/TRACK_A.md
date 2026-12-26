# Track A: resipi daripada kemunculan mentah

26 Disember 2026. Semua nombor [measured], **exact** (forward-backward, bukan sampel THRML), kecuali dilabel lain.
**Verdict: separuh berjaya, tetapi tidak cukup untuk Modal.**
- Ya: daripada field rawak dan tanpa label, latihan menemui wheel yang memihak kepada makna berlainan. SENSE .631 (3 seed), lawan .510 jika konteks dikocok semasa latihan.
- Tidak: mutu statik field sangat lemah (TOPIC .595). M = .613, **kalah** kepada penambahan vector pada field purata ORACLE (.695).
- Tidak: SENSE itu **tidak melebihi konteks sahaja** (.634, tanpa field perkataan langsung). SENSE sahaja bukan bukti gating.
- Syarat berhenti pelan "M ladder < M penambahan" kena. Resipi mentah ini sendiri tidak patut ke S4.

## 1. Resipi R1 (dipilih)
| Perkara | Nilai |
|---|---|
| Kemunculan | tetingkap ±8, perkataan rank 100–4,999 dengan baris guru, 2,000 setiap pasangan (panel C), nisbah asal dikekalkan |
| Belah | satu jiran rawak = v+; semua jiran lain = petunjuk c, purata berpemberat idf (host), skala ×3 |
| Negatif | v− "lain": jiran rawak daripada kemunculan rawak lain bagi pseudo-word sama; v− "noise": kiraan^.75. Berat 50:50, satu setiap jenis |
| Loss | ½ s(S(v+)−S(v−lain)) + ½ s(S(v+)−S(v−noise)), s(x) = softplus(−4x)/4. Terbatas bawah, jadi gradient mati sendiri |
| Model | ladder 32 hub, K = 1.25, J = 1 |
| Update | Adam lr .03, 400 langkah, batch 64 setiap pasangan (25,600 triple setiap pasangan), clip ±2.4 |
| Mula | normal(0, .5). Field lain beku: jadual distilled `reads_K1.25_J1.0_gnews+v3`, seed 0–2 |

Had |h| dicapai oleh hanya .08% field; clip tidak aktif, loss yang mengehadkan. lr, clip, β, skala dan batch **tidak ditala**. ×3 diwarisi daripada probe pelan.
Kod pantas disemak lawan `rw.logZ`: beza S ≤ 2.1e-6, gradient relatif 5.7e-7.

## 2. Keputusan: panel C DEV (100 pasangan, 3,200 kemunculan)
Purata 3 seed (seed = field rawak **dan** seed jadual). AB = perkataan asal betul lawan salah.

| Lengan | SENSE | TOPIC | M | AB |
|---|---|---|---|---|
| **R1 ladder** | **.631** (.631/.634/.628) | .595 | **.613** (.614/.614/.611) | .657 |
| R1, konteks dikocok semasa skor | .500 | .628 | .564 | .497 |
| R1, tanpa konteks | .500 | .658 | .579 | .500 |
| Dilatih dengan konteks dikocok | .510 | .680 | .595 | .513 |
| Hub dikongsi K = 0, resipi sama | .620 | .527 | .573 | .652 |
| Penambahan, field R1 (λ .25 / 1) | .571 / .624 | .464 / .322 | .517 / .473 | .584 / .656 |
| Konteks sahaja (λ → ∞), jadual spin sama | .634 | .273 | .454 | .672 |
| Field purata ORACLE + konteks (λ .25) | .538 | .851 | **.695** | .600 |
| ORACLE wheel dibahagi tangan, ladder (seed 0) | .609 | .899 | .754 | .638 |
| ORACLE dibahagi tangan, hub dikongsi K = 0 (seed 0) | .587 | .849 | .718 | .615 |

Beza berpasangan (purata 3 seed, bootstrap 95% atas pasangan):
| R1 ladder tolak | SENSE | M |
|---|---|---|
| dikocok semasa skor | +.131 [.110, .153] | +.049 [.033, .066] |
| dilatih dikocok | +.121 [.103, .139] | +.018 [.004, .032]; seed 2 sahaja: CI merangkumi 0 |
| hub dikongsi K = 0 | +.011 [.002, .019]; CI setiap seed merangkumi 0 | +.039 [.032, .047]; > 0 setiap seed |
| purata ORACLE + konteks λ = .25 | +.092 [.077, .108] | **−.082 [−.096, −.068]** |
| konteks sahaja | −.004 [−.017, .010] | +.159 [.147, .170] |

Pasangan seimbang / condong: SENSE .640 / .621, M .626 / .599. Condong tidak meruntuhkan pembahagian.

## 3. Ketulenan blok (identiti digunakan untuk skor sahaja)
d_b = purata log R_b atas jiran A tolak jiran B. **imbangan** = 1 jika kedua-dua makna mendapat jumlah |d| yang sama. **sebelah** = kadar wheel bersebelahan sama tanda, tolak kebetulan. **potongan** = |d| yang dijelaskan oleh satu potongan terbaik (1 = dua blok bersih; dicari maksimum, jadi garis dasar bukan 0).

| Field | imbangan | sebelah | potongan |
|---|---|---|---|
| R1 ladder (seed 0/1/2) | .81/.83/.82 | **.079/.078/.075** | **.72/.73/.70** |
| Dilatih dikocok | .77/.78/.78 | .006/.002/.001 | .54/.49/.50 |
| Hub dikongsi K = 0 | .87/.89/.89 | .018/.019/.017 | .58/.60/.58 |
| ORACLE dibahagi tangan | .83 | .285 | .96 |
| ORACLE purata | .55 | −.045 | .49 |

Rantai K memang mengumpulkan makna secara bersebelahan (.077 lawan .018 bagi K = 0), tetapi hanya kira-kira satu perempat daripada kesan bahagi tangan. Ia **blok separa**, bukan dua blok bersih.

## 4. Sebahagian SENSE bukan milik perkataan itu
Kawalan tambahan: skor dengan field pseudo-word **lain** (swap). SENSE masih .553/.562/.561, bukan .5. Jadi kira-kira .06 daripada lebihan .13 ialah "relay" umum: wheel menghantar persamaan c–v tanpa mengira perkataan. Baki ~.07 khusus kepada w.
Cadangan: **wajibkan swap dalam protokol beku**; konteks dikocok tidak mengesan relay ini.

## 5. Kenapa TOPIC rendah
[Inferred] Jiran tetingkap ialah perkataan yang *muncul bersama* w, bukan yang *serupa* dengan w, sedangkan jadual beku menyusun perkataan mengikut persamaan guru. Sasaran v+ salah jenis untuk ruang ini.
Bukti sokongan: bermula daripada field bahagi tangan ORACLE dan dilatih R1 (seed 0), SENSE naik .609 → .664 tetapi TOPIC jatuh .899 → .636, M .754 → .650. Objektif itu sendiri memusnahkan mutu statik; ini bukan sekadar masalah permulaan rawak.
Ini menyokong Track G (sasaran daripada guru), atau tambahan sasaran statik. Kedua-duanya belum diuji di sini.

## 6. Tiga resipi yang dicuba (tiada lagi selepas ini)
| Resipi | Panel C seed 0: SENSE / TOPIC / M | Panel lama, separuh genap |
|---|---|---|
| R1 | .631 / .597 / .614 | .624 / .573 / .598 |
| R2: + negatif "topik sama, w tiada" (konteks paling serupa daripada 16 kemunculan pseudo-word lain) | .623 / .609 / .616 | .626 / .585 / .606 |
| R3: R2 + winner-take-all antara dua separuh rantai, median batch sebagai pengimbang | .579 / .651 / .615 | tidak dijalankan |

M sama bagi ketiga-tiganya. R1 dipilih kerana paling ringkas dan SENSE tertinggi, **selepas** melihat seed 0 panel C; jadi seed 0 bukan ujian bebas (seed 1–2 berkongsi pasangan yang sama). Kontras "konteks tidak serupa" ditulis dalam kod tetapi tidak sempat dijalankan; K bertahap tidak dicuba.

## 7. Bentuk integer untuk THRML
Gradient tepat: ∂log Z/∂h = Σ P(hub on) × terbitan log R. Maka peraturan §4 (bacaan hub × kiraan) ialah gradient yang betul, dua fasa v+ dan v−, dengan petunjuk sama. Semua ujian di bawah masih guna jangkaan tepat, seed 0:

| Peraturan | SENSE | M | Catatan |
|---|---|---|---|
| Adam, loss terbatas (R1) | .631 | .614 | rujukan |
| **SGD biasa**, berat softplus, lr 4 | .627 | .617 | Adam tidak diperlukan |
| SGD, berat 0/1 (kemas kini hanya jika S(v+) − S(v−) < .1), lr 2 | .600 | .601 | integer + satu perbandingan |
| SGD linear + clip sahaja (§4 seperti ditulis), lr 1 / 4 | .522 / .525 | .572 / .574 | **gagal** |

**Peraturan §4 tanpa margin gagal**: clip sahaja tidak mencukupi; ia menjadi satu makna (imbangan .44). Margin wajib.
- R1/R2: Δh = berat × [bacaan × kiraan(v+) − bacaan × kiraan(v−)]; berat 0/1 daripada perbandingan. R2 hanya menukar sumber v− (host memilih kemunculan).
- R3: seperti di atas, tetapi hanya separuh rantai yang menang (jumlah bacaan hub konteks, ditolak ambang median) dikemas kini.
- Masalah terbuka: berat memerlukan S(v+) − S(v−), iaitu nisbah log Z. Bacaan hub 0–8 tidak memberinya terus. Proksi (contohnya jumlah hub `d` on) **belum diuji**.

## 8. Tidak disahkan
- Tiada sampling THRML; bias pada M = 32 ialah soalan Track B.
- Hub dikongsi dilatih pada skala konteks ×3 yang sama; ia tidak ditala, jadi kelebihan M +.039 mungkin mengecil.
- λ penambahan dilihat pada DEV yang sama (memihak kepada lawan). Lawan PCA dan dua prototaip: Track D.
- "Purata ORACLE" menggunakan field distilled A dan B; field tunggal terlatih untuk token gabungan mungkin lebih lemah atau lebih kuat.
- Hanya pseudo-word; polisemi sebenar tidak disentuh. Jadual asas distilled, jadi bukan "dari kosong".

## 9. Keputusan dan langkah seterusnya
Jangan bawa R1 ke Modal. H1 lulus lemah (SENSE ≥ .55, blok melebihi kocok); H2 lulus pada M, hampir tiada pada SENSE; H3 gagal lawan field purata.
Satu ujian terbatas yang dicadangkan: gabungkan isyarat makna R1 dengan sasaran yang mengekalkan TOPIC (Track G), margin sama, dan syarat M > penambahan terbaik serta SENSE > swap.

Fail: `.tmp/tracks4/A/` — `lib.py` (model, latihan), `prep.py` (panel lama), `clean.py` (panel C), `c1.py`–`c4.py` (lengan), log `c1_a, c2_a, c3, c4`, field `H_*.npy`.
