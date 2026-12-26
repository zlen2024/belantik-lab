# S: spin membaca pilihan lembah dan skor; host hanya membilang (dibekukan 26 Disember 2026 sebelum TEST-2 dibina)
**Mengapa.** Selector spin (G2) tersekat. Menolak field terus oleh ayat gagal pada DEV (M .703 lawan .729 dua lembah), jadi tidak diteruskan. Di sini tiada formula tenaga dan tiada selector.
**Bacaan** (`spin_read_v1`, graf sama, hub dimatikan, 240 spin, 288 edge): skor dua vector = kiraan +1 pada spin b − kiraan pada spin a.
1. Pilih: A_k = bacaan(baris konteks k, field ayat), 1,024 sweep. Lembah = k dengan kiraan lebih besar; seri → lembah 1. Tiada bias kedalaman.
2. Skor: bacaan(baris lembah itu, calon atau separuh kanan), 256 sweep.
**Host masih:** k-means luar talian, baris konteks (purata kluster), purata idf field ayat, menormalkan field, menulis program, membilang dan membanding kiraan. Rantai hub digunakan semasa latihan sahaja.

**S-A, kesetiaan** (panel pseudo-word TEST; **sudah dibuka** oleh kaedah formula, jadi bukan bukti makna baharu; 3 seed, baris sampel):
- A1: (betul − .5) bacaan spin / (.685 formula − .5) ≥ .90, had bawah bootstrap ≥ .80. A2: betul − ayat dikocok: ≥ .10, had bawah > 0.
**S-B, ujian belum dibuka** (TEST-2: 300 perkataan sebenar seterusnya dalam turutan hash R; tiada satu pun digunakan sebelum ini; artikel sama). Baris utama dan kluster rawak dilatih oleh sampel THRML, 3 seed. U seperti `PROTOCOL_R.md`, semua daripada kiraan spin.
- B1: U − .5 ≥ .03, had bawah > 0, setiap seed > 0. B2: U − U(jauh, artikel sama): had bawah > 0. B3: U − U(kluster rawak): had bawah > 0. B4: lembah minoriti ≥ 20% bagi ≥ 50% perkataan.
**Kawalan:** semua coupling bacaan 0, seed 0: |U − .5| ≤ .015.
LULUS = A1, A2, B1–B4 dan kawalan. Konteks sahaja (juga dibaca oleh spin) dilaporkan; jika menang, ia masuk tajuk. Diskor sekali.
**Sudah dilihat pada DEV:** betul .69 (tepat); U .544–.550 (tepat), .551 (THRML 1,024/512, seed 0); konteks sahaja .65.
