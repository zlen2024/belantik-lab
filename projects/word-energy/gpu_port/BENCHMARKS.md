# Ukuran masa

| Tarikh | Pendekatan | Mesin / backend | Tetapan (M3, k, bil. posterior) | Kompil pertama (s) | s / posterior | s / langkah (144) | Speedup lawan pt_cf_cached | Commit |
|---|---|---|---|---|---|---|---|---|

| 2026-12-01 | A1 | Laptop / CPU | fixture sintetik; pertama | >120 s, dihentikan semasa compile | belum | belum | belum | tiada |
| 2026-12-02 | A2 | Laptop / CPU | ujian parity RNG alias, satu fixture | 204.232 s jumlah ujian | tidak diasingkan | belum | belum | belum commit |
| 2026-12-02 | A2 | Laptop / CPU | ujian parity A/B/A, k=1/k=2, CF off | 118.692 s jumlah ujian | tidak diasingkan | belum | belum | belum commit |
| 2026-12-02 | A2 | Laptop / CPU | 116 kes Tier A, M3 dan R | tidak diasingkan | median M3: rujukan 6.43 s, calon 2.09 s; median R: 38.57 s vs 14.26 s | belum | nisbah median kira-kira 3.08× M3 dan 2.71× R, bukan GPU | belum commit |

Tier A ialah perbandingan bersiri pada laptop yang dikongsi; masa cold/hot tidak diasingkan dan beban boleh berubah. Nisbah di atas ialah nisbah median, bukan perbandingan GPU atau benchmark satu langkah 144 posterior. P47 melaporkan `7.95 → .80 s/posterior` pada laptop untuk sampler asal/cached; itu bukan prestasi port ini.
