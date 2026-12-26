# Dua lembah setiap perkataan, dilatih daripada sampel THRML (dibekukan 26 Disember 2026, sebelum TEST dibina)
Pelan: `notes/W2E_CONTEXT_PLAN2.md` §5. DEV sudah dilihat (`d1_result.json`). Simulator THRML, bukan chip. Pseudo-word, bukan polisemi sebenar.

**Dakwaan.** Selepas dilatih melalui sampel THRML, landscape satu pseudo-word mempunyai dua lembah spin, dan ayat menentukan lembah mana lebih dalam dengan betul lebih kerap daripada ayat dikocok; tanpa rantai semasa latihan ia lebih lemah.

**Model.** Dua baris 48 field setiap perkataan (int32, LSB 2^-13), mula **rawak**; jadual 5,000 perkataan beku dan **distilled** (`sgns_distill_v1`). Coupling tetap J = 1, K = 1.25; 271 spin, 414 edge, grid Z1 ideal (`graph.json`). Peraturan `distill.sampled` tidak berubah: Δh = −(bacaan hub − sasaran) × (kiraan on − off). 240 kemas kini × 8 pasangan setiap baris = 1,920.
**Dibuat oleh host, bukan spin:** k-means konteks (PCA-200, k = 2, tanpa label), sasaran guru, purata konteks, bias kedalaman, dan pilihan p(baris | ayat) dengan formula tepat. Penilaian memakai formula tepat atas field yang dilatih oleh sampel.
**Data.** TEST: 300 pasangan baharu (tiada perkataan dikongsi dengan DEV), ayat daripada artikel yang tidak digunakan untuk melatih baris atau DEV. Artikel itu pernah dibaca oleh `meaning_v2/reference.py`, dan guru v3/sgns300 mungkin pernah dilatih atasnya. Nama lembah = calon terdekat antara 20.

| Lengan sampel (Modal T4) | Seed |
|---|---|
| Dua baris, K = 1.25 / K = 0 (jadual K yang sama) | 0, 1, 2 |
| Satu baris; dua baris dengan kluster rawak (K = 1.25) | 0 |

Lengan tepat: K = 1.25, K = 0, K = 0 purata hub oleh host. Lawan vector: dua prototaip, penambahan ×.25/.5/1, shortlist; jadual spin dan PCA-48.

| Syarat (TEST, sampel K = 1.25; purata 3 seed; bootstrap 95% atas pasangan) | Lulus jika |
|---|---|
| V1 dua lembah | ≥ 2 minimum dalam ≥ 90% kemunculan (satu daripada setiap 8 diuji) dan nama berbeza ≥ 75%, setiap seed |
| V2 ayat | betul − purata 5 kocokan ≥ .10, had bawah > .05, setiap seed > 0 |
| V3 rantai | V2 − V2 K = 0 sampel **dan** − V2 K = 0 purata hub: kedua-dua had bawah > 0 |
| V4 bukan topik artikel sahaja | dekat − jauh (≥ 100 token): had bawah > 0 |
| V5 sampling | V2 sampel / tepat ≥ .90, had bawah ≥ .80 |
| V6 berasingan | mutu M − penambahan dan − shortlist, jadual spin sama: had bawah > 0 |

LULUS = V1–V5. Jika dua vector atau penambahan PCA setanding atau menang (sudah berlaku pada DEV), itu dinyatakan di tajuk. Pasangan dengan < 8 ayat setiap makna digugurkan oleh `panel.py` dan dilaporkan.
**Kill sebelum TEST:** lengan sampel DEV memberi V5 < .80; kos terkumpul fasa > USD 2; NaN. TEST dibuka sekali; tiada penalaan selepasnya.
