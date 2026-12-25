# Keputusan: SGNS dilatih daripada sampel spin THRML atas rantai wheel

26 Disember 2026. [Protokol beku](W2E_SCALE_PROTOCOL.md) (commit 497999d), [matlamat](W2E_SCALE_GOAL.md), [kritikan 3](W2E_SCALE_CRITIC3.md). Nombor penuh: `experiments/w2e/sgns_scale_v1/test_result.json`. Simulator, bukan chip.

**Verdict: embedding SGNS boleh dilatih dari nombor rawak dengan sampel spin THRML sahaja, atas graf yang degree maksimumnya 10 dari D = 16 hingga 256 (latihan sampel diuji sampai D = 64; D = 256 hanya placement). Ia mencapai 98–99% gain gradient tepat dan 94–99% gain Word2Vec pada D = 8, 32, 64. Tetapi rantai antara wheel tidak terbukti membantu latihan sampel, jadi dakwaan "satu graf bersambung" digugurkan bagi versi ini.**

Gain = AUC − .5 dalam membezakan jiran sebenar daripada perkataan rawak. Gain mutlaknya kecil bagi semua model (AUC kira-kira .55–.56), termasuk Word2Vec: V = 1000 dan 190 artikel.

## Syarat (TEST diskor sekali, 3 seed)

| Syarat | Ukuran | 95% CI | Seed | Keputusan |
|---|---|---|---|---|
| G5 slope gradient, D = 8 / 64 | .9985 / 1.0004 | ± .002 (SE) | | lulus |
| G6 tepat / Word2Vec, D = 8 | .964 | .947–.978 | .978 .948 .964 | lulus |
| G6 D = 16 | .972 | .955–.989 | .978 .969 .970 | lulus |
| G6 D = 32 | .978 | .965–.991 | .965 .999 .971 | lulus |
| G6 D = 64 | .973 | .955–.989 | .963 .976 .981 | lulus |
| **G7 sampel / tepat, D = 8** | **.980** | .963–1.000 | .937 1.016 .992 | **lulus** |
| **G8a sampel / tepat, D = 32** | **.990** | .974–1.005 | .983 .987 1.001 | **lulus** |
| **G8b sampel / tepat, D = 64** | **.987** | .979–.996 | .982 .994 .985 | **lulus** |
| G9 rantai, tepat, D = 32 | +.0033 | .0025–.0041 | +.0034 +.0040 +.0025 | lulus |
| **G9 rantai, sampel, D = 32** | +.0009 | .0000–.0017 | **−.0003** +.0018 +.0011 | **GAGAL** |
| Hub perlu dibaca, D = 8 | .0013 lawan .0481 | | | lulus |
| Kawalan J = 0 dan kocok | \|gain\| ≤ .0036 | | | lulus |

Slope gradient (G5) hampir tidak peka kepada bacaan hub. Semakan yang peka ialah slope P̄: 1.021 ± .013 (D = 8) dan 1.017 ± .009 (D = 64), dengan bias +.0003 dan +.0004.

G1–G4 (degree, dua warna, sijil Z1 ideal, tau) dinilai sebelum beku dan tidak berubah.

| Sampel / Word2Vec (bukan gate) | Nisbah | 95% CI |
|---|---|---|
| D = 8 | .945 | .930–.958 |
| D = 32 | .964 | .944–.984 |
| D = 64 | .989 | .967–1.010 |

Word2Vec lebih baik pada D = 8 dan 32. Pada D = 64 bezanya tidak dapat dibezakan daripada sifar.

## Apa yang tidak boleh didakwa
- **Satu graf bersambung.** Tanpa rantai (K = 0), latihan sampel D = 32 hampir sama. Perkongsian utama antara wheel ialah CPU yang mempurata kiraan hub.
- **Chip menghasilkan skor yang sama.** Semua gate memakai P̄ yang dikira tepat. Jika skor dibaca daripada kiraan spin hub (20,000 pasangan, 1 negatif, seed 0): D = 8 .0427 dengan 1024 sampel dan .0279 dengan 128, lawan .0482 tepat; D = 32 .0493 dan .0284, lawan .0543.
- **Satu Hamiltonian tetap.** Ini tiga program atas satu placement; CPU menulis semula field dan coupling setiap fasa.
- **Sinonim atau makna.** Persamaan makna tidak diuji.
- Kelajuan, tenaga atau pelaksanaan chip.

## Penyimpangan dan kegagalan
- Jadual pertama (512/128/64, dengan spin perantara) gagal: .0535, 89% (seed 0, DEV lama). Pembaikan: edge terus dalam fasa terkunci (Track A dan B) dan lebih banyak sampel.
- Grid lr kawalan blind D = 32 dilanjutkan melepasi 1.6 (2.24, 3.2, 4.5), di luar senarai titik dalam protokol. Ini memberi kawalan peluang terbaik.
- Semakan silang: sampler terbina THRML dengan spin perantara, 1024/512/128, D = 8, lr .4, DEV lama: .0545 (91%) dan .0565 (101%) bagi seed 0 dan 1.
- Blind D = 32 mencapai .0060 (TEST-A) dan .0137 (TEST-B), jadi sebahagian kecil isyarat boleh dipelajari tanpa membaca hub. Blind D = 8 pada TEST-B ialah .0097.

## Kos
Modal T4, kira-kira USD 2.4 (anggaran daripada masa berjalan; akaun ini ditampung kredit, jadi bil sebenar setakat ini USD 0). Had yang diluluskan: USD 5.

## Seterusnya
Versi rantai kuat tanpa purata hub oleh CPU telah dilatih pada D = 24 dan 48 dan disahkan pada TEST yang lain: [W2E_CHAIN_RESULT.md](W2E_CHAIN_RESULT.md).
