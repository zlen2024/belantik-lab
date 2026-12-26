# Track E: persediaan pelancaran (27 Disember 2026)
**Keputusan: run akhir boleh dilancar di bawah USD 5, tetapi belum sedia. Pada 28M pasangan, 8 lengan + pilot dijangka USD 2.76; jumlah (timeout × kadar) ialah USD 3.98, atau USD 4.63 jika setiap container di-preempt sekali. Pelancaran masih disekat: lr K = 0 belum dipilih, `pool.py` belum disalin, kod belum di-commit.** Tiada run Modal dibuat. Tiada apa-apa dibayar.

Fail: `.tmp/tracks5/E/` (`sim.py`, `modal_sim.py`, `graph.json`, `graph_before.png`, `model_record.json`; semakan: `test_sim.py`, `check_layout.py`, `check_driver.py`, `record_draft.py`).
**Istilah.** *Preemption* = Modal mengambil semula container dan memulakan input yang sama semula, walaupun `retries=0`. *Volume* = cakera Modal yang kekal selepas container mati. *Bit-sama* = setiap nombor dalam jadual sama tepat.
## 1. Kos (masa T4 direkod × skala linear; inferens)
Direkod pada D 48, 4,669,440 pasangan: K 1.25 = 250.5 / 253.3 / 255.6 s; K 0 = 99.0 / 100.1 / 101.8 s. Yang paling lambat dipakai. Kadar T4 + 2 core + 4 GiB = USD .000185/s (halaman harga Modal dibaca semula). Jangkaan termasuk 60 s persediaan.

| D 96 | 14M: s / USD / timeout | 28M: s / USD / timeout |
|---|---|---|
| K 1.25, setiap seed | 1,593 / .29 / 2,130 s | 3,125 / .58 / 4,050 s |
| K 0, setiap seed | 670 / .12 / 960 s | 1,281 / .24 / 1,740 s |
| J 0 atau guru dikocok, 4.67M | 571 / .11 / 840 s | sama |
| **8 lengan + pilot, jangkaan** | **USD 1.57** | **USD 2.76** |
| jumlah (timeout × kadar), termasuk startup 180 s | 2.48 | 3.98 |
| + satu preemption setiap lengan | 3.13 | **4.63** |

- Skala D 48 → 96 belum diukur. Selepas pilot, driver membaca masa pilot dan mengira semula semua timeout.
- Pada 28M, ulangan satu lengan K 1.25 hanya muat selepas run pertama ditutup pada kos sebenar.
## 2. Semakan yang lulus (saiz kecil: V 600, D 12, CPU)
| Semakan | Hasil |
|---|---|
| Sama dengan `distill.py` tanpa pasangan larangan | bit-sama: hostavg (exact) dan own reads (THRML) |
| Proses dibunuh selepas checkpoint, kemudian disambung | bit-sama 7/7: pooled, own, w2v, dikocok (exact); reads K 1.25, K 0, J 0 (THRML) |
| `pool.sampled` Track C (versi 27 Dis, 00:15) dibunuh dan disambung | bit-sama |
| Checkpoint daripada config lain | ditolak |
| Had masa → jeda → pelancaran baharu | bit-sama; cubaan ketiga dan masa habis ditolak |
| Pasangan larangan | 30,302 dicabut dalam 983,040 (senarai ujian buatan), 0 dilatih |
| Susun atur container dibina semula daripada senarai fail | satu lengan kecil D 96 dengan `pool.py` Track C siap |
| Driver dengan fungsi palsu | setiap gate menyekat; 8 container; ledger menyimpan kos terburuk sebelum spawn |

**Belum diuji:** bahagian Modal sebenar (image, `with_options`, Volume commit, `--fetch`) dan sambungan bit-sama pada GPU T4. Pilot ialah ujian pertama untuk image dan Volume.
## 3. Apa yang dihantar ke Modal
Kod (11 fail kecil + sumber `thrml`), baris guru sebagai nombor (30,168 × 300 float16, 18.1 MB) dan pasangan larangan sebagai nombor baris. **Tidak dihantar:** perkataan, skor benchmark atau DEV, ayat, secret. Pasangan larangan menunjukkan baris mana yang akan diuji, bukan jawapannya.
## 4. Graf D 96
543 spin (s 96, t 96, a/b/c 288, hub 32, relay 31), 830 edge tetap, degree 2 / 3.06 / 8, dua warna (224 / 319), kotak 194 × 78. Sijil susunan **lulus**, digest `8a39a8f6…`. Ideal Z1 grid, not a chip run. PNG sudah dilihat: tiada label bertindih.
## 5. SATU cadangan
Salin `sim.py`, `modal_sim.py`, graf, record dan `pool.py` Track C ke `experiments/w2e/sim9_v1/`, isi `LR` dan `PAIRS`, commit, kemudian lancar **pilot sahaja** (4.67M, 5,000 baris, jangkaan USD .11, terburuk .26 dengan preemption). Lancar `final` hanya jika dry run selepas pilot masih menunjukkan kos terburuk di bawah baki. Jika nisbah masa pilot melebihi kira-kira 1.15 pada 28M, guna 14M.
## 6. Risiko
- Modal boleh preempt GPU dan `retries=0` tidak menghalangnya. Masa dan bilangan cubaan disimpan pada Volume: cubaan ketiga ditolak. Ini had perisian, bukan had bil; container yang tergantung dan di-preempt boleh melebihi anggaran. Tetapkan juga budget workspace di Modal jika mahu had keras.
- Kos bina image dan bil sebenar tidak dikira. Ledger `budget.json` bermula pada USD 0 untuk fasa ini.
- Menukar kod atau tetapan selepas pelancaran memberi folder Volume baharu, jadi checkpoint lama tidak disambung. Beku dahulu.
- Run berhenti jika field melebihi 4 (peraturan pelan) dan tidak memberi jadual akhir.
- Lengan exact saiz penuh pada laptop: kira-kira 5 minit (pooled) dan 3 minit (Word2Vec) bagi 28M, tetapi RAM puncak 1,260 MB, melebihi had 900 MB swarm. Guna checkpoint kerana had slot 300 s.
