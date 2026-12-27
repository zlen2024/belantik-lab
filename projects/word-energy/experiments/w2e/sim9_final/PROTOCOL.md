# sim9_final: latihan THRML akhir dan ujian sekali (beku sebelum latihan berbayar, 27 Disember 2026)
**Soalan:** bolehkah embedding 96 dimensi yang dilatih oleh kiraan spin THRML mengalahkan Google News pada tiga ujian yang belum pernah diskor untuk student ini? Simulator THRML, bukan chip.
**Model:** 30,168 perkataan x 96 field (11.6 MB). Graf `../sim9_v3/graph.json`: 32 wheel W3 tanpa rantai (543 spin, 512 bersambung, 768 edge), 32 bacaan x 32 hub, jadual integer tetap 1,025 nilai di CPU. Coupling di dalam wheel digunakan; coupling rantai tidak.
**Latihan:** guru `../sim9_v3/runs/teacher_v3.npz` (Google News + v3 + .7 v2-wide + Qwen2-VL-2B lapisan 7), 56M pasangan dicabut, s 1.2, LSB 2^-17, seed 1, 2, 3. 7,876 pasangan dilarang (`runs/banned_final.npy`: sembilan set, DEV dan tiga ujian akhir).
**Ujian:** `final_simverb` (1,810 pasangan dalam jadual), `final_mturk771` (524), `final_rw` (384 daripada 1,822 sahaja). Hanya lajur perkataan dibaca setakat ini (`pairs.py`). Vocabulary tidak ditambah untuk ujian; liputan Rare Words yang rendah dilaporkan.
**Pembanding, semua pada pasangan yang sama:** Google News (biasa dan centred), Word2Vec 300 tempatan, Word2Vec dilatih pada pasangan guru yang sama (56M, D 96, seed sama), versi formula tepat, versi rantai (formula), guru, PCA-96 (p 1 dan 1.5).

| Syarat | Peraturan (purata tiga set sama berat, purata 3 seed, bootstrap pasangan 10,000) |
|---|---|
| F0 masuk | DEV: persetujuan guru THRML / formula tepat >= .95. Gagal: ujian tidak dibuka |
| F1 utama | spin THRML - Google News centred: CI > 0 = menang |
| F2 | spin THRML - Word2Vec pasangan sama: CI > 0 menang; had bawah > -1 tidak lebih teruk; CI < 0 kalah; selain itu tidak dapat ditentukan |

Keputusan setiap set, bootstrap perkataan (lebih ketat), PCA dan guru dilaporkan juga, termasuk kekalahan. Satu bukaan sahaja (`judge.lock`). Run yang gagal = tiada hasil, tiada seed ganti.

**Perubahan daripada PLAN2 P3, dibuat sebelum mana-mana skor akhir dibaca:**
1. Pengguna meminta v4 dikeluarkan daripada jadual (27 Dis 2026). Pembanding utama v4 centred diganti dengan Google News centred. Keputusan v4 pada sembilan set (tidak dapat ditentukan, +.01 [-2.16, 2.22]) kekal dalam nota lama dan tidak ditulis semula.
2. PLAN2 menetapkan berhenti jika lebar CI > 3 mata. Simulasi (`power.json`, gold sintetik): 3.4-3.8 lawan Google News, 2.0-2.3 lawan Word2Vec. **Had itu tidak dipenuhi untuk F1.** Aku teruskan kerana had itu direka untuk margin 1 mata terhadap v4; F1 hanya menguji menang, jadi CI lebar menyukarkan kelulusan, bukan memudahkannya. Beza F1 di bawah kira-kira 2 mata mungkin tidak dapat dikesan.

**Pendedahan:** guru mengandungi v3 dan v2-wide (dilatih dengan Wiktionary dan label Qwen); pasangan latihan mereka sudah dibuang daripada fail ujian (`manifest.json`). Data pralatihan Qwen dan Google News tidak boleh diaudit. Fail ujian pernah dilihat untuk v4 dan v5. Google News ialah sebahagian daripada guru, jadi menang F1 tidak bermaksud spin menemui makna sendiri.
**Tidak boleh didakwa:** kelajuan atau tenaga chip; kelebihan rantai; menang ke atas v4.
**Kos:** dijangka USD 1.10, terburuk 1.77, had kelulusan USD 2.

**Pindaan 1 (sebelum ujian dibuka, semasa latihan THRML berjalan):** baseline Word2Vec pasangan sama dengan lr .5 (tetapan 28M) meletup pada 56M (field > 4 pada chunk 40/227). Lr dipilih semula daripada {.18, .25, .35} pada seed 1 mengikut persetujuan guru DEV tertinggi antara run yang selesai, kemudian tiga seed. Ini memihak kepada baseline; resipi spin tidak ditala semula.
Keputusan pindaan 1: persetujuan guru DEV seed 1 ialah 87.0 / 88.8 / 90.0 bagi lr .18 / .25 / .35; **lr .35** dipilih (kadar stabil terbesar yang diuji; .5 meletup).

**Pindaan 2 (selepas ujian dibuka, hasil semakan Opus; teks beku di atas tidak diubah):**
1. "Pasangan sama" bermaksud guru, larangan, seed dan peraturan cabutan yang sama. Run THRML di Modal mencabut jiran yang sedikit berbeza daripada run di laptop (jumlah dilatih seed 1: 50,146,701 lawan 50,146,019; sebab mungkin `argpartition` bergantung pada CPU). Hanya lengan formula berkongsi pasangan yang betul-betul sama.
2. Pendedahan guru dibetulkan: v2-wide dilatih daripada corpus, bukan Wiktionary/Qwen. v3 bermula daripada RoBERTa2Static dan memakai Wiktionary/label Qwen. Tiada pasangan positif latihan dalam ujian, tetapi 34 daripada 2,718 pasangan pernah menjadi calon negatif v3.
3. Projek ini pernah menskor tiga set yang sama pada 23 Dis untuk v3, v2-wide, v4, v5 dan Google News. Yang baharu bagi set ini ialah student ini, `teacher_v3` dan lapisan Qwen2-VL.
4. Lebar CI F1 sebenar 4.18, melebihi had 3 dalam PLAN2.
