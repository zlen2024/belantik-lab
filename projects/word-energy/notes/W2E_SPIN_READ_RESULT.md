# Keputusan: skor, persamaan dan jiran dibaca daripada kiraan spin

26 Disember 2026. Protokol beku `7ad57a0`, diskor sekali. Simulator THRML sahaja, bukan chip. Tiada latihan baharu, kos USD 0. Model: `sgns_vocab5k_v1` (5,000 perkataan, D = 48, 3 seed, dilatih daripada sampel).

**Semua syarat lulus.**

| Ujian | Formula host | Kiraan spin | Nisbah atau skor [95%] | Syarat |
|---|---|---|---|---|
| R1 gain pasangan, 300 artikel baharu | .0865 | .0838 | .969 [.956, .982]; seed .965 / .981 / .959 | ≥ .95, bawah ≥ .90 |
| R2 usage, 100,000 pasangan | .675 | .665 | .985 [.984, .987] | ≥ .95 |
| R2 MEN, 899 pasangan | .508 | .492 | bawah .396 | bawah > 0 |
| R3 recall@10 lawan cosine, 50 carian | 1 | .648 | [.621, .674]; seed .652 / .676 / .616 | ≥ .60, bawah ≥ .50 |
| Kawalan, semua coupling 0 | – | .00003 | – | ≤ .01 |

Word2Vec pada pasangan sama: .1005. Bacaan spin / Word2Vec = **.834** [.817, .851]. Word2Vec masih menang.

## Cara
Tapak yang sama seperti latihan; hub dan relay dimatikan (240 spin aktif, 288 edge). Skor = kiraan b − kiraan a, 1,024 sweep. Carian jiran: 256 sweep bagi 5,000 calon, kemudian 8,192 sweep bagi 100 terbaik.

## Tafsiran
- **Diukur:** host tidak perlu mengira P(y) atau cosine untuk mendapat skor pasangan dan susunan persamaan yang hampir sama.
- Kos bacaan: kira-kira 3% gain pasangan. Kira-kira satu pertiga daripada 10 jiran teratas berbeza daripada cosine; susunan umum kekal.
- Pada DEV (seed 0) nisbahnya 1.00 dan recall .735; TEST lebih rendah, jadi pakai nombor TEST.

## Had
- **Jumlah kerja belum terbukti berkurang.** Jika host membilang bit, ia membaca 96 spin × 1,024 sweep setiap pasangan, lawan 48 pendaraban. Ia hanya menjimat kerja jika peranti ada pembilang sendiri; tidak diketahui bagi Z1.
- Rantai dan hub tidak digunakan semasa membaca. Manfaat rantai datang daripada latihan.
- Membandingkan s dengan t tanpa coupling memerlukan lebih sedikit sampel (Track B), tetapi host perlu membanding setiap pasangan bit.
- Host masih memilih pasangan, menulis field, menukar program, menormalkan vektor sekali, mengemas kini jadual dan menyusun kiraan.
- Artikel R1 tidak pernah dilatih, tetapi pernah menyumbang kepada rujukan usage `meaning_v2`. Rujukan R2 sudah digunakan sebelum ini.

## Pembetulan selepas kritikan bebas (26 Disember 2026)
Sumber: `notes/scale3_tracks/TRACK_F.md`. Nombor dan verdict beku tidak berubah.
- Skor yang dibaca ialah **dot product tanh**: E[b − a] = pemalar + .289 Σ tanh(h)tanh(g) (enumerasi 2e-8; identiti satu kumpulan disahkan dalam Lean). Ia bacaan vektor biasa oleh spin, bukan bacaan model tenaga rantai.
- Kehilangan kira-kira 3% itu ialah pada 1,024 sweep, dan kemungkinan besar noise persampelan.
