# Protokol v2 (v2c): SGNS atas rantai wheel

25 Disember 2026. Matlamat: [W2E_SCALE_GOAL.md](W2E_SCALE_GOAL.md). Kritikan: [1](W2E_SCALE_CRITIC1.md), [2](W2E_SCALE_CRITIC2.md), [3](W2E_SCALE_CRITIC3.md). **Dibekukan 26 Disember 2026** dengan commit yang mula-mula mengandungi fail ini. Track: [A](scale_tracks/TRACK_A.md), [B](scale_tracks/TRACK_B.md), [D](scale_tracks/TRACK_D.md), [E](scale_tracks/TRACK_E.md). Belum ada skor DEV/TEST baharu dilihat.

## Model
- D dimensi dibahagi kepada M = D/4 wheel. Setiap wheel ada satu hub y_b dan, bagi setiap dimensi d, spin s_d (perkataan tengah), t_d (perkataan konteks) dan 3 spin pembantu yang menghidupkan coupling J = 1 antara s_d dan t_d hanya apabila y_b = +1 (α = 1.2). s_d, t_d tidak disambung terus.
- Hub disambung dalam **rantai terbuka** (bukan ring), K = .5 setara, sebagai 3 edge bersiri melalui 2 spin relay. Rantai, bukan ring, kerana ia tersusun secara berkala pada grid Z1.
- Field tetap f pada setiap hub supaya purata P(y_b=+1) = 1/6 apabila tiada bukti.
- Parameter: 2 jadual × 1000 × D. Tiada parameter lain. J, K, α, f tetap.
- Skor = P̄ = purata P(y_b=+1) atas hub. Semua gate memakai P̄ yang **dikira tepat oleh CPU**. Skor daripada kiraan hub spin (THRML, 1024 sampel, 20,000 pasangan TEST rawak) dilaporkan berasingan selepas gate, bukan gate. Jangan panggil P̄ tepat sebagai "skor chip".

## Peraturan pembelajaran (ralat bersama)
r = P̄ − label, satu nombor untuk semua wheel; gradient dimensi d = r × (E[s_d | y=+] − E[s_d | y=−]), sama bagi t_d.
Ia **bukan** gradient tepat bagi satu loss. Ia peraturan tempatan: kiraan hub + statistik dua fasa.
- Lengan tepat: P̄ dan momen daripada formula tertutup.
- Lengan sampel: THRML sahaja, 3 rantai bebas setiap pasangan (jadual 1024/512/128):
  - bebas, graf penuh: warm-up 64, 128 sampel, untuk P̄;
  - hub +1: warm-up 32, 1024 sampel, untuk E[s], E[t];
  - hub −1: warm-up 32, 512 sampel.
- **Fasa terkunci diprogram semula pada site yang sama.** Apabila hub dikunci, nilainya diketahui, jadi suis tidak diperlukan. Edge sedia ada s–a dan t–b membawa J = 1 terus: (s, a) memegang field (h, g) dan (t, b) memegang (g, h), iaitu dua replika bebas yang dipuratakan. Coupling lain, c, hub dan relay 0. Bagi hub −1, J = 0. Taburan (s, t) sama tepat dengan gadget penuh. Varians × sweep berbanding sampel bebas turun dari kira-kira 8.2 ke 1.4.
- **Akibatnya ini tiga program atas satu placement, bukan satu Hamiltonian tetap. Suis tiga spin dan rantai hanya disampel dalam fasa bebas**, dan hanya menentukan P̄. E_on dan E_off datang daripada satu edge s–t.
- **Sampler.** Enjin block Gibbs THRML 0.1.4 dengan conditional sampler dan penjana rawak sendiri (rw_fast.py), bukan `SpinGibbsConditional`. Kebarangkalian flip sama hingga 1.2e-7. Laporan mesti menyebutnya.
- **Peranan host.** CPU mempurata semua hub, menghantar satu ralat kepada semua wheel, mendarabnya dengan beza momen, dan menetapkan semula field setiap pasangan. Perkongsian ini ialah laluan utama maklumat antara wheel, lebih penting daripada K. Lengan "ralat sendiri" ialah gradient tepat bagi −log P(semua y_b = label).

## Data
FIT: 190 artikel WikiText-2 (PW-TRAIN), V = 1000, 5 negatif. DEV baharu: 50 artikel WikiText-103; TEST baharu: 200 artikel (data_manifest.json). TEST dibahagi ikut nombor artikel: TEST-A (genap) untuk G6/G7, TEST-B (ganjil) disimpan untuk G8.

## Lengan (600k pasangan positif, batch 256, SGD, lr menurun linear, seed 0–2)
1. Word2Vec, D = 8, 16, 32, 64, offset −log 5.
2. Rantai wheel tepat, D = 8, 16, 32, 64.
3. Ablasi, D = 8 dan 32: K = 0; ralat setiap wheel sendiri (tiada perkongsian); J = 0; konteks dikocok.
4. Rantai wheel sampel, D = 8 (G7), 32 dan 64 (G8).
5. Rantai wheel sampel dengan K = 0, D = 32 (G9).
6. Kawalan "hub tidak dibaca" (blind), tepat, D = 8 dan 32: P̄ digantikan 1/6, jadi fasa bebas, suis dan rantai tidak digunakan.
7. Kawalan bagi lengan sampel, D = 8 dan 32: J = 0 (semua edge selain hub–relay dimatikan) dan konteks dikocok.
Latihan dijalankan pada GPU Modal T4 dengan train_many.py, yang memberi embedding yang sama seperti train.py bagi lengan tanpa sampel (beza ≤ 2.5e-6). Pengguna meluluskan maksimum USD 5.

## lr
Dipilih pada DEV baharu, purata gain 3 seed, berasingan bagi setiap lengan dan D (pick.py). Grid: Word2Vec D = 8 {.1–.4}, D = 16 {.07–.4}, D = 32, 64 {.05–.28}; wheel tepat D = 8 {.14–.8}, D = 16, 32 {.1–.56}, D = 64 {.1–.4}; K = 0 dan ralat sendiri {.14–.8}; sampel {.2, .28, .4}; blind {.05–.56}. Titik ialah .05, .07, .1, .14, .2, .28, .4, .56, .8, 1.12, 1.6. Jika yang terbaik di hujung grid, tambah satu titik sehingga tidak lagi; test_final.py enggan berjalan jika lr di hujung. Kawalan memakai lr lengan yang dikawalnya.

## Syarat lulus (semua atas gain = AUC − .5)
- G1–G3: degree ≤16 dan tidak naik dengan D, dua warna, spin/edge linear, sijil Z1 ideal D = 8, 64, 256.
- G4: (nilai pada DEV lama: 26.9 → 44.8, nisbah 1.67; tau masih naik dengan D, jadi jangan tulis "malar") tau hub pada ≥96 pasangan terlatih, D = 64 ≤ 2 × D = 8; dan graf mesti bersambung.
- G5: slope gradient sampel lawan tepat 1 ± .03 pada D = 8 dan 64 (purata banyak cabutan bebas atas ≥500 pasangan, dengan sampler dan jadual akhir; check_final.py); laporkan juga noise, bias P̄ dan slope momen.
- G6 (TEST-A): wheel tepat / Word2Vec ≥ .90 pada setiap D; pada D = 8 had bawah 95% ≥ .85; setiap seed ≥ .80.
- G7 (TEST-A): sampel / tepat ≥ .90, had bawah ≥ .85, D = 8. Laporkan juga sampel / Word2Vec.
- G8 (TEST-B): syarat G7 pada D = 32 (G8a) dan D = 64 (G8b). Setiap seed ≥ .80 bagi G7 dan G8.
- Ablasi: K = 0 dan ralat tidak dikongsi dilaporkan; kocok |gain| ≤ .01; J = 0 |gain| ≤ .01 (tepat dan sampel).
- Bagi G6–G8, gain penyebut mesti ≥ .03 supaya dua gain hampir sifar tidak lulus sebagai nisbah.
- Hub perlu dibaca: gain blind D = 8 (TEST-A) ≤ separuh gain wheel tepat.
- Kawalan J = 0 bagi lengan tepat hanya semakan kod (embedding tidak bergerak). J = 0 bagi lengan sampel ialah kawalan sebenar, tetapi ia tidak mengasingkan suis.
- **G9 (satu graf):** gain K = .5 tolak gain K = 0 pada D = 32, berpasangan, bagi lengan tepat (TEST-A) dan lengan sampel (TEST-B), dilaporkan berasingan: had bawah 95% bootstrap artikel > 0 dan positif pada setiap seed. Jika gagal, dakwaan "satu graf bersambung" digugurkan, dan hasil hanya menyokong "wheel bebas dengan ralat yang dikongsi oleh host".
- TEST-A dan TEST-B diskor sekali oleh test_final.py, selepas semua lengan siap dan lr dipilih. Setiap gate dilaporkan, lulus atau gagal. Tiada latihan semula selepas itu.

## Sebelum beku: apa yang sudah dilihat pada DEV lama
Lengan sampel D = 8, 3 seed, lr .4: gain .0567, .0570, .0572, iaitu .985 daripada lengan tepat dan .953 daripada Word2Vec. Run sampel D = 8 dan D = 32 yang dilatih sebelum protokol dibekukan memakai FIT sahaja, dan digunakan semula tanpa latihan baharu. Jadual awal 512/128/64 gagal (.89, seed 0).

D = 32, 3 seed, lr .28: gain .0627, .0607, .0618, iaitu .985 daripada lengan tepat dan .962 daripada Word2Vec.

## Had yang mesti dinyatakan
Simulator, bukan chip. J, K, α dan jadual ditala pada DEV lama; Word2Vec hanya ditala lr. Reka bentuk dan jadual sampel dipilih pada DEV lama. Word2Vec D = 8 sudah mencapai kira-kira 91–95% gain D = 32, jadi G8 bukti lemah bahawa dimensi tambahan digunakan. Kemas kini parameter, pemilihan negatif dan P̄ − label dibuat oleh CPU. Tiada dakwaan kelajuan atau tenaga.
