# D1: semakan DEV penentu sebelum Modal (dibekukan 26 Disember 2026)
Sumber: `notes/W2E_CONTEXT_PLAN2.md`. Semua kiraan tepat (transfer matrix), CPU, simulator; bukan sampel THRML, bukan chip.
**Sudah dilihat sebelum dibekukan:** seed 0 penuh (termasuk V3 hostavg dan V4); bias kedalaman direka selepas melihat seed 0. Seed 1 dan 2 belum dijalankan. Jadi ini semakan ulangan pada DEV, bukan ujian.

**Model.** Dua baris field setiap pseudo-word (100 pasangan DEV Track C), dilatih dari **nombor rawak** oleh peraturan distill (1,920 pasangan perkataan setiap baris; jadual 5,000 perkataan beku, distilled). Prototaip guru: k-means konteks host dalam PCA-200, tanpa label. Label sebenar untuk skor sahaja. Skala konteks 2; bias selector menyamakan dua kedalaman tanpa label.
**Ukuran.** Ayat menentukan lembah spin terdalam; betul jika calon terdekat dengannya (antara 20) ialah jiran makna sebenar. V2 = betul − purata 5 kocokan ayat. Unit: pasangan; purata 3 seed; bootstrap 95%.

| Syarat | Lulus jika |
|---|---|
| V1 | ≥ 2 minimum dalam ≥ 90% kemunculan dan nama dua lembah berbeza ≥ 75%, setiap seed |
| V2 | ≥ .10, had bawah > .05, setiap seed > 0 |
| V3 | V2 K=1.25 tolak V2 K=0 **dan** tolak V2 K=0 purata hub oleh host: kedua-dua had bawah > 0 |
| V4 | tetingkap ayat − tetingkap ≥ 100 token jauh dalam artikel sama: had bawah > 0 |

Modal hanya jika V1–V4 lulus. Tiada resipi kedua. V6 (mutu lawan penambahan dan shortlist pada jadual sama) dilaporkan sahaja.
Lawan vector (dua prototaip dan penambahan, jadual spin dan PCA-48) dilaporkan dengan ukuran yang sama. Dua vector sudah menang pada seed 0 (+.24 lawan +.19); jika kekal, ia masuk tajuk.
