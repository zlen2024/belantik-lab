# Protokol: rantai kuat tanpa perkongsian hub oleh CPU (pengesahan)

26 Disember 2026. Dibekukan dengan commit yang mula-mula mengandungi fail ini, sebelum TEST-2 diskor dan sebelum mana-mana model D = 48 dilatih.

**Soalan:** bolehkah wheel berkongsi maklumat melalui spin sahaja, apabila dilatih daripada sampel THRML?

**Model:** wheel 3 dimensi, satu relay setiap pautan, K = 1, J = 1. Setiap wheel memakai ralat hubnya **sendiri**, P(y_b=+1) − label; CPU tidak mempurata hub semasa latihan. Versi tepat ialah gradient −log P(semua y_b = label). D = 24 (135 spin, 206 edge) dan D = 48 (271 spin, 414 edge), degree maksimum 8, dua warna, sijil Z1 ideal lulus. Skor penilaian = purata P(y_b=+1) tepat atas hub, jadi CPU masih mempurata hub semasa **menilai**.

**Sampler:** enjin THRML 0.1.4 dengan conditional sampler dan RNG sendiri. Sampel/warm-up: hub +1 1024/32, hub −1 512/32, bebas 512/256. Slope gradient D = 24: 1.006 ± .004.

**Data:** FIT sama seperti sgns_scale_v1. lr dipilih pada DEV lama v1 (purata 3 seed): Word2Vec {.1,.14,.2,.28}; tepat {.2,.28,.4,.56}; sampel {.28,.4}. TEST-2: 200 artikel WikiText-103 yang belum pernah digunakan (test2_manifest.json).

**Lengan (seed 0–2):** Word2Vec; tepat K = 1 dan K = 0; sampel K = 1 dan K = 0; pada D = 24 dan 48. Kawalan sampel D = 24: J = 0 dan konteks dikocok.

**Syarat (gain = AUC − .5; bootstrap artikel; penyebut ≥ .03):**
- H1: sampel / tepat ≥ .90, had bawah ≥ .85, setiap seed ≥ .80, pada D = 24 dan 48.
- H2: sampel K = 1 tolak sampel K = 0: had bawah > 0 dan setiap seed > 0, pada D = 24 dan 48. Ini syarat "satu graf".
- H3: tepat / Word2Vec ≥ .90, had bawah ≥ .85, setiap seed ≥ .80, pada D = 24 dan 48.
- Kawalan: |gain| ≤ .01.
Sampel / Word2Vec dilaporkan, bukan syarat. TEST-2 diskor sekali. Semua syarat dilaporkan.

**Sudah dilihat pada DEV lama, D = 24:** sampel K = 1 .0573, K = 0 .0477; tepat K = 1 .0589, K = 0 .0486; Word2Vec .0630.

**Had:** simulator, bukan chip; reka bentuk dipilih pada DEV lama; lr sampel mempunyai dua titik sahaja kerana had kos.
