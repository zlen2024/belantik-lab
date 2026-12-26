# Keputusan H: landscape ikut ayat sepadan dengan penilaian manusia (rho .27), tetapi konteks sahaja lebih baik (.46 jadual spin, .44 PCA) dan BERT .59

26 Disember 2026. RAW-C, 530 pasangan ayat, 100 perkataan kabur, 3 seed; skor manusia dibuka sekali. Simulator THRML, bukan chip. Protokol beku `ca7e35a`: [PROTOCOL_H.md](../experiments/w2e/context_rows_v1/PROTOCOL_H.md). RAW-C: Trott & Bergen 2021, https://aclanthology.org/2021.acl-long.550/ ; repo tidak menyatakan lesen, jadi data tidak di-commit.

| Gate beku | Keputusan | |
|---|---|---|
| H1 rho ≥ .10 | .266 [.168, .364]; seed .299, .234, .266 | lulus |
| H2 lawan kluster rawak | +.149 [.036, .263] | lulus |
| H3 dalam perkataan yang sama | .292 [.201, .380] | lulus |
| H4 lawan konteks jadual spin sahaja (berasingan) | **−.189** [−.287, −.091] | **gagal** |

| Kaedah | rho semua | rho dalam perkataan |
|---|---|---|
| BERT / ELMo (nilai diterbitkan) | .586 / .526 | .627 / .631 |
| Konteks jadual spin sahaja | .455 | .502 |
| Konteks PCA-48 sahaja | .437 | .564 |
| Penambahan PCA-48 ×1 / ×2 / ×4 | .403 / .414 / .427 | .533 / .542 / .555 |
| Dua vector PCA-48, b = 5 / 10 / 20 / keras | .287 / .282 / .263 / .136 | .329 / .308 / .279 / .216 |
| **Dua lembah, sampel THRML** | **.266** | **.292** |
| Dua lembah, tepat | .274 | .299 |
| Kluster rawak, sampel | .118 | .098 |

Tanpa perkataan yang pernah diuji: .272 (446 pasangan). Perkataan jadual 5,000 sahaja: .284 (167 pasangan).

**Bacaan**
1. Pertama kali landscape ikut ayat diuji terhadap manusia, dan isyaratnya wujud pada setiap seed, bukan sekadar identiti perkataan.
2. Dua lembah kelihatan setara dengan dua vector PCA (.266 lawan .263–.287, pilihan lembut); beza itu **tidak diuji secara formal**.
3. Konteks sahaja menang. Jadual yang menghasilkan .455 itu sendiri dilatih oleh sampel THRML; perbandingan cosine itu dibuat oleh host dan tidak memakai perkataan sasaran. Tafsiran: memampatkan ayat kepada pilihan antara dua lembah membuang banyak maklumat.
4. Resipi yang sama boleh menambah perkataan baharu: 134 perkataan konteks dilatih satu baris setiap satu (korelasi dengan cosine guru .72).

**Had.** Host mencari makna, memilih lembah dan mengira skor. Makna datang daripada guru (Google News + v3). 142 pasangan tidak diliputi, jadi BERT/ELMo di sini juga hanya pada 530 pasangan. Kebanyakan ayat ada satu perkataan konteks. RAW-C kini **sudah digunakan**.
**Kos.** 3 run Modal T4, anggaran USD 0.08; bil belum disemak.
