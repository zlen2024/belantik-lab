# Protokol beku: word energy embedding (distill), V = 5,000, D = 48
26 Disember 2026. Simulator THRML sahaja. Dibekukan sebelum hakim TEST dibuka dan sebelum sebarang latihan sampel.

**Soalan.** Bolehkah graf Ising bersambung, bermula daripada nombor rawak, belajar makna perkataan daripada guru melalui sampel THRML, dan memberi setiap perkataan energy landscape yang membawa makna itu?

**Guru.** Google News 300D + field v3 (RoBERTa2Static, dilatih dengan ranking Qwen), digabung. Guru memilih pasangan dan memberi sasaran integer 0–8 sahaja; vektornya tidak disalin. CPU mengira cosine guru. Makna datang daripada guru, bukan daripada spin. v3 dahulu dipilih memakai panel sinonim WordNet; perkataan carian panel itu dibuang daripada hakim, tetapi risiko kecil kekal, jadi lengan Google News sahaja (tepat) dilaporkan juga.

**Model.** Satu jadual field (5,000 × 48, int32 × 2^-13, 0.96 MB). 16 wheel W3 berantai, 271 spin, 414 edge, J = 1, K = 1.25 (couplings tetap). Peraturan: −(kiraan hub − sasaran) × (kiraan on − kiraan off).
**Latihan.** 4.9M pasangan (6,144 setiap update), separuh daripada 300 jiran guru (tau 2), separuh rawak seragam; b = 2, s = 0.7; S 512 → 32; 8 bacaan. 10% pasangan (hash) tidak pernah dilatih. Tetapan dipilih pada hakim DEV dengan gradient tepat dan surrogate.

| Lengan | Seed | Jenis |
|---|---|---|
| reads K = 1.25 (utama) | 0,1,2 | sampel THRML |
| reads K = 0 | 0,1,2 | sampel THRML |
| reads J = 0; guru dikocok | 0 | sampel THRML, kawalan |
| own K = 1.25 lr .8; K = 0 lr .4; hostavg K = 0 lr 1.6; Word2Vec lr .4; own Google News sahaja | 0,1,2 | tepat |
| PCA-48 guru, kuasa .5 (terbaik pada DEV); guru penuh; spin dari kosong (WikiText) | – | rujukan |

**Hakim utama.** `judge_test_V5000.json`: 1,363 perkataan carian, sinonim WordNet lawan 100 pengalih sama kekerapan (sha256 bermula 91f5422a37a7b3c8). Gain = AUC − .5, purata setiap perkataan carian. Bacaan: cosine field ditolak purata. Bootstrap 4,000 atas perkataan carian; lengan = purata 3 seed.

| Syarat | Lulus jika |
|---|---|
| G0 sah | guru ≥ .10; \|J = 0\| dan \|dikocok\| ≤ .02 |
| G1 belajar | sampel − spin dari kosong, had bawah > 0 |
| G2 rantai | sampel K = 1.25 − sampel K = 0, had bawah > 0 dan setiap seed > 0 |
| G3 sampling | sampel / tepat ≥ .90, had bawah ≥ .85 |
| G4 landscape bermakna | gain "shape" (korelasi tenaga dua perkataan atas 4,096 corak spin tetap) / gain vector ≥ .85, had bawah ≥ .80 |
| G5 landscape bukan vector | median bahagian varians tenaga yang bukan jumlah spin tunggal ≥ .10, setiap seed |
| G6 setanding PCA | sampel / PCA-48 ≥ .95, had bawah ≥ .90 |

G0–G5 menentukan LULUS bagi matlamat. G6 dilaporkan berasingan: jika had atas (sampel − PCA) < 0, tajuk mesti berkata PCA menang. Word2Vec dan hostavg dilaporkan dengan CI, bukan syarat.
**Deskriptif:** MEN, SimLex, WordSim (sudah pernah dilihat), fidelity pasangan simpanan, jiran terdekat contoh. Tiada penalaan selepas TEST. Landscape dikira tepat oleh CPU; padanan dengan THRML disemak berasingan pada model akhir.

## Penyelewengan, dicatat sebelum TEST dibuka (26 Disember 2026)
- Seed 0 berantai dilatih di laptop (CPU). Tujuh lengan sampel lain dilatih di Modal T4 dengan kod, pasangan dan tetapan yang sama, kerana masa. Run laptop yang bertindih dihentikan dan tidak digunakan.
- `arms.py` menerima indeks pilihan supaya lengan boleh berjalan serentak. Resipi, syarat dan `test.py` tidak berubah.
- Skor DEV seed 0 berantai (.372) sudah dilihat sebelum lengan lain siap; tiada tetapan diubah selepas itu.
