# Keputusan: ayat memilih lembah yang betul pada pseudo-word (.685; kebetulan .50). Host yang memilih; dua vector PCA (.736) dan konteks PCA sahaja (.702) lebih tepat

**Pembetulan selepas critic Opus** ([W2E_CONTEXT_ROWS_CRITIC.md](W2E_CONTEXT_ROWS_CRITIC.md)); gate dan nombor asal tidak berubah. Diagnostik di bawah dibuat selepas TEST dibuka.
- **V1 bukan bukti makna:** kluster rawak juga memberi dua lembah dalam 100% kemunculan (K = 0: 59–62%). Yang bermakna ialah nama berbeza dan V2.
- **V3 ialah kesan jadual, bukan latihan baris:** pada jadual K = 1.25 yang sama, baris yang dilatih dengan K = 0 memberi V2 .175 lawan .185. Rantai menyumbang kira-kira +.010 [.005, .017] dalam latihan baris konteks; bakinya datang daripada jadual 5,000 perkataan fasa lepas.
- **"Seri dengan penambahan PCA" hanya pada ×1.** Penambahan ×4 .705, konteks PCA sahaja tanpa perkataan .702. Ujian nama tidak memerlukan perkataan itu.
- **"Sampel" merujuk latihan sahaja.** Host memilih baris dan membaca kedalaman dengan formula tepat; sampler belum menunjukkan spin bertukar lembah. .098 daripada .184 kekal dengan ayat jauh dalam artikel sama.
- **Lean** (`TwoRows.lean`, tiada `sorry`): dalam setiap lembah dan bagi setiap ayat, spin yang kedua-dua barisnya bertanda sama mesti mengambil tanda itu. Ayat hanya boleh menggerakkan spin yang dua barisnya tidak bersetuju.

26 Disember 2026. TEST dibuka sekali: 300 pseudo-word baharu (600 perkataan, tiada yang dikongsi dengan DEV), 9,600 ayat, 3 seed. Simulator THRML, bukan chip. Protokol beku `3394ddd`, TEST dibina selepas `6ece3e9`: [PROTOCOL.md](../experiments/w2e/context_rows_v1/PROTOCOL.md). Pelan: [W2E_CONTEXT_PLAN2.md](W2E_CONTEXT_PLAN2.md).

**Apa diuji.** Dua perkataan tidak berkaitan digabung jadi satu token. Token itu mendapat dua baris field (dua landscape), dilatih dari nombor rawak oleh sampel THRML. Ayat memilih lembah mana lebih dalam. Betul = lembah itu terletak paling dekat dengan jiran makna sebenar, antara 20 calon.

| Syarat beku | Keputusan TEST | |
|---|---|---|
| V1 dua lembah ≥ 90% | 99.8–100%; nama berbeza 91–93% | lulus |
| V2 betul − ayat dikocok ≥ .10 | **+.184** [.169, .199] | lulus |
| V3 rantai, lawan K = 0 sampel / K = 0 purata hub oleh host (tepat) | +.115 [.102, .129] / +.080 [.069, .091] | lulus |
| V4 ayat − bahagian lain artikel yang sama | +.086 [.075, .097] | lulus |
| V5 sampel / tepat | .994 [.981, 1.006] | lulus |
| V6 mutu lawan penambahan / shortlist, jadual spin sama | +.035 [.027, .043] / +.021 [.014, .029] | lulus |

| Kaedah | Lembah atau nama betul | Mutu M |
|---|---|---|
| **Dua vector PCA-48, dipilih host** | **.736** | **.810** |
| Dua vector, jadual spin | .732 | .782 |
| **Dua lembah, sampel THRML, K = 1.25** | **.685** | **.736** |
| Penambahan PCA-48 ×1 | .675 | .731 (λ dipilih) |
| Shortlist PCA-48 | – | .760 |
| Penambahan, jadual spin ×1 | .644 | .701 (λ dipilih) |
| Dua lembah, K = 0 + purata hub oleh host (tepat) | .603 | .654 |
| Dua lembah, K = 0 (sampel) | .568 | .620 |
| Kluster rawak, K = 1.25 (1 seed) | .538 | .678 |
| Satu baris, tanpa konteks (1 seed) | satu lembah | .700 |

**Bacaan**
1. Dalam simulator, latihan sampel cukup untuk memberi satu perkataan dua lembah yang dipilih oleh ayat.
2. Rantai hub membantu melatih **jadual perkataan**; dalam latihan baris konteks sumbangannya kira-kira .01 (lihat pembetulan). Ia tidak membantu memilih: Track H.
3. Model spin **kalah** kepada dua vector biasa (−.050 dan −.055) dan seri dengan penambahan PCA ×1 (+.011 [−.004, .025]), tetapi kalah kepada ×2, ×4 dan konteks PCA sahaja.
4. Kira-kira separuh kesan V2 (.086 daripada .184) hilang apabila ayat diganti dengan bahagian lain artikel yang sama; bakinya boleh diterangkan oleh topik artikel.

**Dibuat oleh host, bukan spin:** mencari dua makna (k-means), sasaran guru, purata konteks, bias kedalaman, p(baris | ayat), dan skor (formula tepat atas field yang dilatih oleh sampel).
**Had.** Pseudo-word, bukan polisemi sebenar; k = 2 diberi; vector campuran guru diberi; jadual 5,000 perkataan distilled; calon dan sasaran dari guru yang sama. V3 terhadap purata hub membandingkan sampel dengan kiraan tepat. Artikel TEST pernah dibaca oleh rujukan makna lama dan mungkin oleh guru. Lengan satu baris dan kluster rawak: satu seed.
**Kos.** Modal T4, 11 lengan (3 DEV + 8 TEST): anggaran USD 0.25; bil belum disemak.

## Tambahan: 12 perkataan sebenar (diagnostik, bukan ujian)
Perkataan dan 24 ayat ditetapkan oleh Track E sebelum sebarang keputusan dilihat. Resipi sama; 24 baris dilatih oleh sampel THRML (3 seed, Modal, anggaran USD 0.06). Peraturan: lembah betul jika lebih dekat dengan perkataan sauh ayat itu daripada sauh ayat satu lagi. Skrip `real.py`, rajah [landscape_two_sentences.png](../experiments/w2e/context_rows_v1/landscape_two_sentences.png) (bank, plant, rock dipilih sebagai kejayaan, spring sebagai kegagalan).

| Kaedah | Ayat betul / 24 (seed 0, 1, 2) | Kedua-dua ayat betul / 12 |
|---|---|---|
| Dua lembah, sampel THRML, K = 1.25 | 19, 18, 18 | 7, 6, 6 |
| Dua lembah, tepat, K = 0 | 14, 14, 13 | 2, 2, 1 |
| Dua lembah, tepat, K = 0 purata hub | 14, 16, 14 | 4, 5, 3 |
| Dua vector PCA-48 / jadual spin | 20, 20, 20 / 18, 19, 17 | 8, 8, 8 / 6, 7, 5 |
| Penambahan ×.5, PCA-48 / jadual spin | 20, 20, 20 / 17, 18, 18 | 8, 8, 8 / 5, 6, 6 |
| Penambahan ×1, PCA-48 / jadual spin | 24, 24, 24 / 24, 24, 23 | 12, 12, 12 / 12, 12, 11 |

**Penambahan ×1 hampir sempurna, tetapi sebahagiannya kerana peraturan ini memihak kepadanya:** banyak perkataan sauh juga muncul dalam ayat, dan penambahan menyalin ayat itu terus. Berhasil dengan jelas (seed 0): bank, plant, light, star, court, note, rock. Gagal: spring, bass, match, bar, charge. Contohnya k-means tidak menemui makna ikan bagi `bass`, atau musim dan mata air bagi `spring`.
12 perkataan terlalu sedikit untuk membuat dakwaan umum.
