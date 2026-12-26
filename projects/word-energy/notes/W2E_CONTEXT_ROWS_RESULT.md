# Keputusan: ayat menentukan lembah mana lebih dalam, tetapi dua vector biasa masih lebih tepat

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
2. Rantai hub membantu **semasa latihan** (jadual dan baris). Ia tidak membantu memilih: Track H.
3. Model spin **kalah** kepada dua vector biasa (−.050 dan −.055) dan **seri** dengan penambahan PCA ×1 (+.011 [−.004, .025]).
4. Kira-kira separuh kesan V2 (.086 daripada .184) hilang apabila ayat diganti dengan bahagian lain artikel yang sama; bakinya boleh diterangkan oleh topik artikel.

**Dibuat oleh host, bukan spin:** mencari dua makna (k-means), sasaran guru, purata konteks, bias kedalaman, p(baris | ayat), dan skor (formula tepat atas field yang dilatih oleh sampel).
**Had.** Pseudo-word, bukan polisemi sebenar; k = 2 diberi; vector campuran guru diberi; jadual 5,000 perkataan distilled; calon dan sasaran dari guru yang sama. V3 terhadap purata hub membandingkan sampel dengan kiraan tepat. Artikel TEST pernah dibaca oleh rujukan makna lama dan mungkin oleh guru. Lengan satu baris dan kluster rawak: satu seed.
**Kos.** Modal T4, 11 lengan (3 DEV + 8 TEST): anggaran USD 0.25; bil belum disemak.
