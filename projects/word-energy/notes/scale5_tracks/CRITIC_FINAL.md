# Kritik sim9_final: ujian sekali pada tiga set (27 Disember 2026)
Pengkritik: Claude Opus 5.6. Simulator THRML, bukan chip. Skrip: `.tmp/tracks7/critic_final/` (a: kira semula, b: contrast, c: DEV, d: cabutan pasangan, e: pertindihan, f: PCA). Tiada model, tetapan atau cara baca baharu diskor pada set akhir; sembilan set tidak dibuka. Label: **[ukur]** diukur, **[inferens]** tafsiran.

**Keputusan.** Nombor betul dan pasangan ujian memang dikecualikan. F1 menang dan F2 kalah, kedua-duanya sah mengikut peraturan beku. Tetapi F1 menguji **guru**, bukan spin: semua student, malah PCA, juga mengatasi Google News. F2 ialah hasil yang bermaklumat tentang spin, dan ia negatif.

**Istilah.** *Guru* = vektor yang ditiru. *Student* = model yang meniru. *Lookup* = jadual tetap di CPU yang menukar kiraan hub kepada ralat. *Centred* = purata vektor ditolak dahulu. *CI pasangan / CI perkataan* = bootstrap atas pasangan / atas perkataan (lebih ketat). *Persetujuan guru* = Spearman antara cosine student dan cosine guru.
## 1. Ketepatan
| Semakan | Hasil [ukur] |
|---|---|
| Kira semula dengan scipy, kod sendiri: semua lengan spin, Word2Vec pasangan guru, Google News, guru, PCA | Sama; beza terbesar setiap seed 3e-14. Word2Vec 300 tempatan tidak dikira semula |
| Bootstrap kedua, seed lain, 3,000 cabutan | F1 +5.65 [3.61, 7.74]; F2 −1.79 [−2.59, −.97] |
| Susunan baris `teacher_v3` lawan `src.npz` | Sama, 30,168 perkataan unik |
| `payload_fin.npz` | X = `teacher_v3`; senarai larangan = `banned_final.npy` (7,876). `teacher_sha256` dalam ketiga-tiga run berbayar sepadan |
| Pasangan akhir dalam jadual (1,810 / 524 / 384) | Semua dilarang; tiada pendua. 0 pasangan dilarang lolos dalam 6 chunk yang dicabut semula |
| Seed, s, b, jumlah pasangan, SHA setiap jadual | Sepadan dengan `result.json` |
| Hakim | SHA sama dengan commit `62d749f`. Syarat DEV di-commit 11:29:49, ujian dibuka 11:30:03 |

**Kesilapan 1: "pasangan yang sama" tidak tepat bagi lengan THRML.**
- [ukur] Lookup tepat, rantai tepat dan Word2Vec melatih jumlah pasangan yang serupa tepat (seed 1: 50,146,019). THRML di Modal melatih 50,146,701; ketiga-tiga seed berbeza. Jika cabutan serupa, jumlah itu mesti sama.
- [ukur] Di laptop, mematikan arahan CPU `X86_V3` mengubah cabutan separuh "jiran": hanya 2.8% kedudukan kekal sama (satu chunk). Separuh rawak kekal 100%.
- [inferens] Punca: susunan `argpartition` dalam `distill.py` bergantung pada CPU. Taburan dan peraturan tetap sama, jadi ini noise seperti seed, bukan bias. F2 tidak terbalik.
- Ayat betul: "guru, peraturan pasangan, larangan dan bilangan pasangan yang sama". Hanya lengan **tepat** berkongsi pasangan serupa.

**Kesilapan 2: pendedahan guru dalam `PROTOCOL.md` tidak tepat.**
- v2-wide dilatih daripada corpus WikiText-103 (keturunan Word2Vec), bukan label Qwen atau Wiktionary (`W2E_E1_DIRECT_RESULT.md`).
- v3 memakai ranking Qwen2.5-7B, dan bermula daripada **RoBERTa2Static**. Sumber luar ini tidak disebut.
- [ukur] Pasangan positif Qwen dan Wiktionary dalam ujian: 0. Tetapi 34 daripada 2,718 pasangan pernah menjadi calon **negatif** v3 (24 / 4 / 6). Skrip pembersih hanya membuang positif. Kesannya mungkin kecil, tetapi "pasangan latihan mereka sudah dibuang" terlalu luas.

Rekod: pada HEAD, `model_record.json` masih `running` tanpa MLflow. `record.py` (belum di-commit) mengisinya; ia patut merujuk `62d749f` untuk hakim dan baseline, bukan `6738e0e` sahaja.
## 2. Kebocoran dan keadilan
**Set akhir bukan "belum dilihat" oleh projek.** [ukur] Pada 23 Dis, v3, v2-wide, v4, v5 dan cosine Google News sudah diskor pada set ini. Gabungan v5 (tiga sumber yang sama) sudah +.8 mata atas Google News di situ (`W2E_V5_GNEWS_RESULT.md`). Jadi pembanding F1 dan arah gabungan itu sudah diketahui. Yang benar: **student ini, guru v3 dan lapisan Qwen2-VL** belum pernah diskor di situ.

**Pembanding utama ditukar.** Atas permintaan pengguna, v4 centred digugurkan **selepas** keputusan sembilan set (+.01 [−2.16, 2.22]) diketahui. Google News centred ialah palang lebih rendah di sana (68.8 lawan 69.8). Pertukaran dibekukan sebelum ujian dan didedahkan, jadi F1 sah untuk soalannya. Soalan utama PLAN2 (lawan v4) **tidak dijawab**.

**Had berhenti CI > 3 dilanggar.** Lebar sebenar F1 = 4.18, lebih besar daripada simulasi (3.4–3.8). Hujah pengarang betul: CI lebar tidak memudahkan kemenangan. Tetapi ia tetap penyelewengan daripada pelan. F2 (lebar 1.63) mematuhi had.

**Lr Word2Vec di hujung grid.** [ukur] Persetujuan guru naik 87.0 / 88.8 / 90.0 bagi .18 / .25 / .35, dan .5 meletup. Lr terbaik mungkin antara .35 dan .5.
- Ini tidak menyelamatkan F2: baseline yang lebih baik hanya membesarkan kekalahan.
- Arah sebaliknya lebih penting: resipi spin **tidak** ditala pada 56M, baseline ditala. F2 = spin tidak ditala lawan Word2Vec ditala.

**Rare Words.** 384 daripada 1,822 (21%), dan 383 pasangan terdiri daripada perkataan dalam senarai 30k kerap. Ia **bukan** ujian perkataan jarang. CI perkataan F1 di situ merangkumi 0 [−1.22, 15.87].

**Dimensi.** Spin 96D lawan Google News 300D memihak kepada Google News dari segi saiz. Tetapi student mendapat empat sumber dan Google News hanya satu. Gaussian (50D) tidak diuji pada set ini.

**Qwen.** Qwen2-VL-2B dan Qwen2.5-7B mungkin pernah membaca set awam ini. Tidak boleh diaudit; larangan pasangan tidak membuang maklumat dalam vektor guru. Kesan ini masuk ke **semua** student, jadi F1 terjejas, F2 hampir tidak.

**PCA.** Kuasa ditukar daripada .5 (sembilan set) kepada 1 dan 1.5 tanpa sebab ditulis. [ukur] Pada DEV, .5 − 1 = −.35 [−1.19, .51], jadi tiada tanda baseline dilemahkan.
## 3. Apa maksudnya tentang spin
| Beza purata tiga set [CI pasangan] | Mata |
|---|---|
| Spin THRML − guru | −2.67 [−4.09, −1.29] |
| PCA-96 p1 − Google News centred | +4.48 (titik) |
| Word2Vec pasangan guru − Google News centred | +7.43 (titik) |
| Spin THRML − PCA-96 p1 | +1.16 [−.15, 2.50], tidak dapat ditentukan |
| Lookup tepat − PCA-96 p1 (post hoc) | +2.22 [.96, 3.46] |
| Word2Vec pasangan guru − PCA-96 p1 (post hoc) | +2.95 [1.82, 4.08] |

- **Disokong:** kiraan THRML cukup untuk melatih 96 field yang mengekalkan 96% skor guru dan 98% skor formula tepat (nisbah titik).
- **Tidak disokong:** spin memberi kelebihan atas dot product. Ramalan "spin ≥ Word2Vec" gagal untuk **resipi ini**.
- **Tidak diuji:** coupling antara wheel (K = 0), chip, kelajuan, tenaga. Lookup, jumlah, update dan cosine semuanya di CPU.

**Pecahan F2 [ukur, post hoc]:** −1.79 = −1.06 [−1.85, −.26] (THRML − formula tepat) + −.73 [−1.44, −.02] (formula tepat − Word2Vec).

| Penjelasan | Bukti | Status |
|---|---|---|
| **Noise sampel THRML** | Bahagian terbesar, kira-kira 60%. Pada DEV, menggabung 3 seed mengecilkan jurang persetujuan guru dengan formula tepat 1.52 → .74. Field membesar: RMS 1.51 lawan 1.20 | **Paling ringkas**; bercampur dengan cabutan pasangan yang berbeza (Kesilapan 1) |
| Respons wheel yang tepu | \|h\| > 1.5 pada 45% field THRML dan 28% lookup, 0% Word2Vec. Bersesuaian dengan tepu, tetapi hanya korelasi | Calon untuk baki .73 |
| Saiz langkah tidak ditala | Pada DEV seed 1, Word2Vec lr .18 (87.0) tidak lebih tinggi daripada lookup (87.4). Jadi sebahagian kelebihan bergantung pada langkah | Calon setara; **tidak dapat dipisahkan** daripada tepu |
| Sasaran terlalu lembut | Semua lengan memakai s 1.2, b 2 yang sama | Tidak boleh menjelaskan beza ini bersendirian |
| Siling P hub | P lookup maksimum .996 | Ditolak |

Baki .73 rapuh: CI hampir menyentuh 0, dan skor manusia DEV menunjuk arah sebaliknya (+.40 [−1.00, 1.89]). CI perkataan F2 purata ialah [−3.25, −.37], tetapi bagi setiap set ia merangkumi 0.

**Hipotesis pesaing terkecil:** beza formula tepat − Word2Vec datang daripada langkah, bukan spin. Ia gugur jika lookup tepat yang ditala masih di bawah Word2Vec pada DEV.
## 4. Ayat
**Boleh:**
1. "Dalam simulator THRML, embedding 96 dimensi yang diajar oleh guru pretrained mendapat 59.9 pada purata SimVerb, MTurk-771 dan subset Rare Words, lawan 54.2 bagi Google News centred (+5.65, CI 95% pasangan [3.60, 7.78])."
2. "Guru itu sendiri mengandungi Google News dan mendapat 62.6. Word2Vec dan PCA daripada guru yang sama juga mengatasi Google News, jadi kelebihan ini datang daripada guru."
3. "Word2Vec 96D yang dilatih dengan guru dan peraturan pasangan yang sama lebih tinggi: 61.7 (spin −1.79 [−2.62, −.99])."
4. "Rare Words: hanya 384 daripada 1,822 pasangan, hampir semuanya perkataan kerap."
5. "Set ini belum pernah diskor untuk student ini, tetapi pernah dilihat oleh projek untuk model terdahulu dan Google News."

Ayat 1 mesti sentiasa disertai ayat 2 dan 3.

**Tidak boleh:** "spin mengalahkan Word2Vec" tanpa menyebut versi mana; "spin lebih baik daripada Google News" tanpa menyebut guru; "belajar makna sendiri"; "menang ke atas v4" atau diam tentang v4 jika sejarah pembanding ditanya; "baik untuk perkataan jarang"; "mengatasi PCA"; "pasangan yang serupa tepat" bagi THRML; "rantai membantu"; "noise ialah **satu-satunya** punca"; apa-apa tentang chip, kelajuan atau tenaga.
## 5. Satu tindakan seterusnya
**Semak semula penjelasan (USD 0, tiada latihan).** Tulis `W2E_SIM9_FINAL_RESULT.md` dengan ayat 1–5, pecahan F2, dan pembetulan Kesilapan 1 dan 2 sebagai pindaan bertarikh (jangan ubah teks beku). Kemudian **tutup tiga set ini**: jangan dipakai lagi untuk memilih resipi.

Jangan bayar run THRML lain untuk mengejar F2: menghapuskan semua noise pun masih meninggalkan titik −.73. Jika pengguna mahu meneruskan, ujian hipotesis pesaing di bahagian 3 ialah langkah berikutnya, pada DEV dan laptop sahaja, dengan protokol baharu.
## 6. Lean
- **Tiada bukti baharu.** F1, F2, noise dan kebocoran ialah dakwaan statistik atau perisian, bukan pernyataan matematik yang tepat.
- Tuntutan yang berkaitan sudah ada dalam `theory/PooledLut.lean`. Dijalankan semula: `lake env lean PooledLut.lean` exit 0; axiom `propext`, `Classical.choice`, `Quot.sound` sahaja.
- `no_chain_ceiling`: satu wheel tanpa rantai mempunyai siling P(hub), jadi respons terhad. `lut_eq_chain_of_equal_evidence`: lookup sama dengan rantai apabila semua hub menerima bukti yang sama.
- **Tidak dibuktikan:** bahawa tepu menyebabkan F2, atau apa-apa tentang latihan, noise, kod atau chip.
## 7. Had kritik ini
Pecahan F2 dan CI post hoc dibuat selepas ujian dibuka, tanpa CI perkataan. CPU sebenar di Modal tidak diketahui; cabutan berbeza dibuktikan melalui jumlah pasangan, puncanya disimpulkan daripada ujian laptop. CI tidak meliputi variasi seed, tetapi seed spin tertinggi (60.03) masih di bawah seed Word2Vec terendah (61.35).
