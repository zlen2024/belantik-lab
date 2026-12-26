# Protokol beku: model spin bersambung pada sembilan set (27 Disember 2026)
Dibekukan sebelum run akhir berbayar dan sebelum sebarang student, guru atau PCA diskor pada sembilan set. Simulator THRML, bukan chip. Reka bentuk: `notes/scale5_tracks/PLAN.md`, Track A–F.
**Model.** Jadual field 30,168 × 96 (int32, 11.6 MB), mula rawak; 32 wheel W3 berantai (543 spin, 830 edge), J = 1, K = 1.25 tetap. Peraturan pooled integer (`pool.py`): −(jumlah kiraan hub − sasaran) × (kiraan on − kiraan off), daripada sampel sahaja: 8 bacaan, warm-up 512, jarak 128, S 512→32, LSB 2^-18. CPU menjumlah hub, menetapkan sasaran dan mengemas kini jadual.
**Guru.** Google News + v3 + .7 v2-wide, PCA-300 kuasa .5. 28M pasangan, b 2, s .7, tau 2, separuh jiran. 10% pasangan (hash) dan semua pasangan sembilan set + DEV tidak dilatih. V = 29,997 kerap + 171 perkataan yang ada dalam senarai ujian/DEV.

| Lengan | Seed | Jenis |
|---|---|---|
| **spin K 1.25** | 0,1,2 | THRML |
| tanpa rantai, ditala penuh (s 1.8, separuh .3, siling .5, LSB 2^-16) | 0,1,2 | THRML |
| J = 0; guru dikocok (4.67M) | 0 | THRML |
| spin; tanpa rantai ditala; lookup host tanpa rantai; Word2Vec pasangan sama (lr .2) | 0,1,2 | tepat |
| peraturan own; guru tanpa v3 | 0 | tepat |
| guru, PCA-96 (kuasa guru .5 dan .75), v4, Google News, Word2Vec 300 tempatan, Gaussian (paper) | – | rujukan |

**Hakim.** `judge.sh` sekali sahaja (`judge9.py` menulis lock). 100 × Spearman, pasangan yang ada dalam semua model, purata skor seed, bootstrap 10,000. MEN edisi lemma.

| Gate | Peraturan |
|---|---|
| G0 semakan pepijat | \|J = 0\| dan \|dikocok\| ≤ 10 pada MEN |
| G1a rantai | spin THRML − tanpa rantai ditala THRML, purata 9: CI > 0 dan seed terendah > seed tertinggi lawan. Gagal: "kelebihan rantai tidak ditunjukkan" |
| G1b | spin tepat − lookup tepat: CI > 0. Gagal: tajuk mesti berkata lookup CPU boleh menggantikan rantai |
| G2 sampel | THRML / tepat ≥ .95, had bawah ≥ .90 |
| L1 | titik > Word2Vec 300 tempatan **dan** > Gaussian pada 9/9 |
| L2 | purata 9 lawan v4 (lebih kuat antara terbitan dan ditolak purata): CI > 0 menang, CI < 0 kalah, selain itu tidak dapat ditentukan |
| L3 | titik > v4 dan > Google News (peraturan sama) pada 9/9 |

Menang setiap set = medan `robust`. L1–L3 dilaporkan juga bagi Word2Vec pasangan sama, tanpa rantai dan PCA-96, kerana aras itu menguji guru, bukan spin. Tiada tetapan diubah dan tiada skor kedua selepas lock; semua lengan diterbitkan.
**Penyelewengan daripada PLAN.** Syarat berhenti "kelebihan rantai < 3 mata DEV" tercetus jika sasaran K = 0 turut ditala (+1.9, Track D). Run diteruskan kerana soalan pengguna ialah skor benchmark, bukan rantai; dakwaan rantai ditarik balik melainkan G1a dan G1b lulus. DEV pilot: THRML 50.93, tepat 51.25.
**Pendedahan.** Sembilan set pernah dilihat dalam projek, dan Track F ternampak skor baseline ditolak purata (v4 69.76, Google News 68.79); tiada tetapan dipilih daripadanya. Hasil exploratory. Had kos fasa USD 5.
