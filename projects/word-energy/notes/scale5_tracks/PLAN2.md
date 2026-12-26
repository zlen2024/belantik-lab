# Pelan 2: kritik pandangan kedua dan fasa seterusnya (27 Disember 2026)
Pengkritik dan perancang: Claude Opus 5.6. Simulator sahaja, bukan chip. Sembilan set **tidak** diskor semula; nombornya dibaca daripada `sim9_v2/result.json`. Probe baharu memakai DEV, guru dan checkpoint sahaja. Kod: `.tmp/tracks7/plan/`. Label: **[ukur]** diukur, **[inferens]** tafsiran atau anggaran.

**Keputusan.** Nombor nota betul dan tiada pepijat yang membalikkan mana-mana gate. Model baharu lebih baik daripada v1, tetapi "menang semua sembilan" tidak realistik (≤ 3%). Langkah pertama: uji **lookup yang benar-benar disampel dengan THRML** lawan rantai (kira-kira USD .59).

**Istilah.** *Lookup* = jadual satu input di CPU yang menggantikan rantai hub. *Sweep* = satu kemas kini semua spin. *Bacaan* = satu kali membaca semua hub. *Persetujuan guru* = Spearman antara cosine student dan cosine guru pada pasangan DEV. *Centred* = purata vektor ditolak dahulu. *Palang* = skor tertinggi antara v4 dan Google News, dua cara baca.
## 1. Kritik pandangan kedua
**Disahkan [ukur].** Jadual, S1–S6, kiraan 9/9, 4/9 dan 6/9, subset, dan kos USD 3.64 sepadan dengan fail. Hakim sama dengan v1, lock baharu, dan syarat dibekukan (`960e1ea`) sebelum run dan sebelum skor. Pasangan sembilan set dan DEV dilarang daripada latihan.

**Perlu dibetulkan dalam `notes/W2E_SIM9_SECOND_LOOK.md`:**
| Baris | Masalah | Ayat yang betul |
|---|---|---|
| 4, 33 | "seri" dengan v4. Protokol S4 berkata "tidak dapat ditentukan" | +.01 [−2.16, 2.22]; CI atas perkataan [−4.27, 3.73]. Beza 2 mata ke mana-mana arah masih mungkin |
| 40 | "menang jelas" SimLex dan "kalah jelas" MEN lawan v4 centred | Jelas hanya dengan CI pasangan. CI atas perkataan merangkumi 0: SimLex [−.56, 7.57], MEN [−2.80, .21] |
| 42 | Kenaikan "daripada resipi, bukan coupling" ditulis sebagai fakta | Ini inferens. Sasaran s dan langkah lr ditukar serentak, dan seed juga berbeza (0–2 lawan 1–3). Sokongan: lookup turut naik 69.7 → 71.3 |
| 35 | +5.20 atas "tanpa rantai" tiada amaran | Ia membandingkan dua **resipi**: K, s, lr, bahagian jiran dan siling semua berbeza. Bukan kesan coupling semata-mata |
| 32, 38 | S3 lulus tanpa konteks | v4, guru, PCA-96, Word2Vec pasangan sama dan lookup juga lulus 9/9. S3 menguji guru, bukan spin |
| tiada | Tidak didedahkan | `PLAN.md` bahagian 6 melarang run kedua pada sembilan set. Pandangan kedua ialah penyelewengan daripada pelan itu |

Kecil: `entry.py` di-commit selepas run siap (`48dd047`), walaupun peraturan ≥ .95 sudah beku lebih awal.

**Kesan memilih resipi selepas set dibuka.**
- [ukur] Resipi dipilih melalui persetujuan guru, dan **ukuran itu sendiri** dipilih kerana ia berkorelasi dengan skor sembilan set (tujuh lengan). Jadi maklumat sembilan set masuk melalui kriteria, bukan melalui label latihan.
- [ukur] Pengesahan pada DEV dengan tiga seed baharu lulus (+2.67, +4.61, +3.50), tetapi skor manusia DEV hanya +.58 [−.93, 2.08].
- [inferens] Bias mungkin kecil kerana hanya satu resipi diskor, tetapi saiznya tidak boleh diukur. S1 ialah bukti exploratory; 69.8 bukan anggaran bebas.

**Hipotesis.** Disokong: sampel THRML boleh menggantikan momen tepat (.989; set terendah RG .963). Tidak disokong: rantai hub diperlukan; lookup lebih tinggi pada ketiga-tiga seed (.85, 1.00, .49). Belum diuji: lookup dengan sampel sebenar.
## 2. Bolehkah semua sembilan dimenangi?
| | SimLex | WordSim | WS-S | WS-R | MEN | MC | RG | YP | Rel-122 |
|---|---|---|---|---|---|---|---|---|---|
| Palang | 45.4 | 72.9 | 80.0 | 66.7 | 78.6 | 81.4 | 80.7 | 58.3 | 69.7 |
| Spin THRML − palang | +1.9 | +1.3 | −.6 | +1.4 | −1.3 | −1.1 | −1.2 | **−6.4** | +.4 |
| Guru − palang | +4.9 | +2.0 | +.7 | +.7 | +2.9 | +4.4 | +4.0 | +5.6 | **−1.5** |

- **Dua syarat bercanggah [inferens, garis lurus antara student dan guru].** YP hanya melepasi palang jika student bergerak ≥ 53% ke arah guru. Rel-122 jatuh di bawah palang selepas 22%. Lebih setia kepada guru **ini** tidak boleh memberi 9/9 pada garis itu.
- Guru di bawah palang pada Rel-122 bukan halangan mutlak: student sudah melebihi guru di situ (70.1 lawan 68.1). Namun ia 100 pasangan, dan CI beza itu merangkumi 0.
- PCA-96 gagal pada WS-S dan Rel-122, jadi D = 96 yang sangat setia pun tidak cukup.

| Hasil | Anggaran [pertimbangan + simulasi kasar `odds.py`] |
|---|---|
| 9/9 titik, guru sekarang, latihan lebih banyak atau D lebih besar | ≤ 2% |
| 9/9 titik, **jika** guru baharu menambah 2 mata pada setiap set dan student bergerak separuh jalan | 20–50% |
| Guru sebegitu ditemui daripada sumber di komputer ini | 5–10% |
| **9/9 titik, keseluruhan** | **≤ 3%** |
| 9/9 dengan CI > 0 pada setiap set | ~0% (MC hanya 30 pasangan) |
| Purata sembilan: titik > v4 centred / CI > 0, dengan latihan lebih banyak | 70% / 15% |

**Yang perlu berubah:** guru dahulu (Rel-122 dan YP serentak), kemudian jumlah latihan, kemudian D. Sasaran sudah dibaiki sekali; pulangan seterusnya mungkin kecil.
**Matlamat jujur:** (a) pada set yang belum dilihat oleh student ini, tidak lebih 1 mata di bawah v4 (had bawah CI > −1); (b) kekalkan ≥ 95% skor guru; (c) jawab dengan sampel sebenar sama ada rantai hub berguna. "Menang semua sembilan" patut digugurkan sebagai syarat tamat.
## 3. Probe baharu: rantai lawan lookup dengan noise sebenar [ukur]
**Bacaan hub THRML sebenar, field terlatih** (256 pasangan × 6 ulangan; diulang dengan jadual lain, 512 × 8, corak sama):
| Cara | Sweep | Bacaan | Noise SD P(hub) | Korelasi satu cabutan dengan nilai tepat |
|---|---|---|---|---|
| Rantai K 1.25 | 1,408 | 8 | .081 | .972 |
| K = 0 + lookup | 64 | 8 | .165 | .863 |
| K = 0 + lookup | 256 | 32 | .093 | .958 |
| K = 0 + lookup | 1,400 | 175 | **.040** | **.992** |

**Latihan V 5,000, 4.67M pasangan, seed 0–2** (noise hanya pada bacaan hub, **dimodelkan**, bukan THRML; rantai = 3 sampel bebas, mengikut Track C):
| Lengan | Persetujuan guru, setiap seed | Purata | r10 |
|---|---|---|---|
| Rantai, noise 8 bacaan | 84.4 / 84.6 / 83.0 | 84.0 | .579 |
| Lookup, 8 bacaan | 80.4 / 81.0 / 82.0 | 81.1 | .529 |
| Lookup, 32 bacaan | 84.7 / 84.0 / 84.2 | 84.3 | .568 |
| Lookup, 175 bacaan | 85.8 / 85.0 / 85.4 | **85.4** | .593 |

- **Bilangan bacaan sama:** rantai menang (+2.8 mata). **Bilangan sweep sama:** lookup menang (+1.4). Lookup menyamai rantai dengan kira-kira 4–5× **lebih sedikit sweep**, tetapi 4–5× **lebih banyak bacaan**.
- Sebab [Lean, bahagian 6]: satu sampel bebas membawa maklumat sebanyak varians kiraan hub, 33.1 bagi rantai lawan 4.4 bagi K = 0. Rantai membayar balik kelebihan itu kerana ia bercampur perlahan.
- Satu-satunya dakwaan rantai yang masih hidup: **"rantai menjimatkan bacaan hub"**. Ia hanya penting jika bacaan lebih mahal daripada sweep di chip, dan itu belum diukur.
- Had: tiada CI, V kecil, fasa clamped tanpa noise.

**Guru, DEV sahaja.** Embedding token Qwen2-VL-2B sudah ada di komputer ini (52% perkataan ada token tunggal; bakinya diisi ridge). Ditambah pada berat .5: +.52 [−.05, 1.14], belum pasti. Tanpa v3, ia menaikkan 50.5 → 52.6. SGNS tempatan: −.30, tutup.
## 4. Pakej kerja, ikut kedudukan
Baki had: kira-kira USD 1.36. Semua boleh berjalan selari kecuali tempat yang dinyatakan. Tiada pakej membuka sembilan set.

**P1. Adakah rantai lebih baik daripada lookup apabila kedua-duanya disampel THRML?** (soalan b)
- Fail: `sim9_v3/pool_lut.py` (kiraan K = 0 → jadual **integer** → ralat; tiada momen formula), `modal_sim.py`, `sim9_v2/entry.py`. Pembanding: tiga run rantai `soft_*` yang sudah ada, pasangan dan seed 1, 2, 3 yang sama.
- Lengan utama: lookup 32 bacaan (256 sweep), V 30,168, 28M pasangan. Lengan kedua jika bajet cukup: 8 bacaan, 2 seed.
- Kos [inferens daripada masa diukur]: 3 × ~1,065 s = **USD .59**, terburuk 1.12. Lengan kedua +.29.
- Hentikan sebelum bayar jika slope update lawan momen tepat di luar .95–1.05 di laptop.
- **Beku:** persetujuan guru DEV, rantai − lookup. CI > 0 dan setiap seed > 0: "rantai lebih baik pada tetapan ini". Had bawah CI lookup − rantai > −1: "lookup menggantikan rantai dengan 5.5× kurang sweep", dan lookup menjadi lengan utama. Selain itu: tidak dapat ditentukan.
- Jangkaan saya: lookup setanding atau lebih tinggi (80%).

**P2. Bolehkah guru lebih baik dibina daripada sumber di komputer ini?** (soalan a)
- Calon tunggal: Qwen2-VL-2B, bahagian teks, vektor lapisan tengah bagi perkataan dalam satu ayat templat, digabung dengan (1, 1, .7). Lapisan dibaca satu demi satu di CPU supaya muat dalam 3 GB. Varian wajib: tanpa v3, kerana v3 pernah melihat pasangan benchmark.
- Fail: `sim9_v3/qwen_rows.py`, `teacher_v3.npz`. Kos: USD 0; beberapa jam CPU [inferens].
- Peringkat 1: 872 perkataan DEV, tiga lapisan ditetapkan dahulu (7, 14, 21), berat .5 dan 1. **Hentikan** jika vektor itu bersendirian < 49.2 pada DEV (tahap Google News).
- **Beku:** guru baharu − guru lama pada DEV, bootstrap berpasangan dengan pembetulan pemilihan (OOB): CI > 0, dan tiada satu pun daripada MTurk atau SimVerb turun > 1 mata. Jika gagal, guru lama kekal.
- Had: DEV hanya mengesan beza kira-kira 1–2 mata. Rel-122 tidak diwakili oleh DEV, jadi pembaikan di situ tidak boleh dijanjikan. Data pralatihan Qwen tidak boleh diaudit.

**P3. Bagaimana menilai dengan jujur sekarang?** (soalan c)
- Sembilan set: **ditutup**. Hasil lama kekal sebagai exploratory; tiada pandangan ketiga.
- Pilihan A (cadangan): `final_simverb`, `final_mturk771`, `final_rw` (2,079 / 544 / 1,156 pasangan dalam vocab v4). Ia pernah dilihat untuk v4 dan v5, tetapi belum untuk student ini. **Perlu izin pengguna.** Pasangannya mesti dilarang daripada latihan oleh skrip yang tidak mencetak kandungan atau skor, jadi jadual lama tidak layak dan perlu dilatih semula.
- Pilihan B (lebih bersih): set awam yang belum pernah diskor dalam repo, contohnya SemEval-2017 Task 2 Bahasa Inggeris. Perlu izin muat turun dan semakan lesen serta pertindihan.
- Pilihan C (paling kuat): 300 pasangan baharu dinilai ≥ 10 orang. Perlu masa pengguna.
- Fail: `sim9_v3/JUDGE.md`, hakim dengan lock dan dry run vektor rawak. Kos USD 0.
- **Beku:** ukuran utama = purata set pilihan, student − v4 centred. Had bawah CI > −1: "tidak lebih teruk"; CI > 0: "menang". Word2Vec pasangan sama, lookup, PCA-96 dan guru mesti ada dalam jadual yang sama. Satu run sahaja.
- **Hentikan** jika simulasi kuasa menunjukkan lebar CI > 3 mata.

**P4. Berapa jurang guru → student boleh ditutup dengan latihan dan D?**
- Lookup momen tepat, V 30,168: 28M / 56M / 112M pasangan pada D 96, kemudian D 192 pada jumlah terbaik. Fail: `sim9_v2/arms.py` disalin ke `sim9_v3/`. Kos: USD 0, kira-kira 3–12 minit setiap run.
- **Hentikan** jika 56M menambah < 1 mata persetujuan guru pada seed 1.
- **Beku:** ≥ +1.5 mata dan CI > 0 pada setiap tiga seed; skor manusia DEV tidak turun > 1 mata.
- Amaran: 3 seed THRML pada 56M ≈ USD 1.0–1.1. Selepas P1 itu **melebihi baki** kira-kira USD .3; perlu kelulusan tambahan.

**P5. Adakah reka bentuk hub yang memberi lebih maklumat bagi setiap sweep?**
- Ukur noise setara bagi K ∈ {0, .5, .75, 1, 1.25} pada bajet sweep yang sama, dengan `noise.py`. Kos USD 0, kira-kira 30 minit.
- **Hentikan dan tutup laluan rantai** jika tiada K > 0 mengalahkan K = 0 pada sweep yang sama. **Lulus:** noise ≥ 20% lebih rendah pada dua jadual dan tiga set pasangan.

**Kebergantungan:** P1 → pilih lengan THRML. P2 + P4 → satu resipi beku. P3 → hakim. Barulah satu latihan akhir. Gabungan ini hampir pasti memerlukan bajet tambahan kira-kira **USD .5–1.0**; jangan lancarkan tanpa kelulusan.
## 5. Satu langkah pertama
**P1:** tulis `pool_lut.py`, sahkan slope di laptop, bekukan syarat dalam commit, tunjukkan graf K = 0 (543 spin, 768 edge; 62 edge rantai dibuang) dan metadata, kemudian 3 run THRML (≈ USD .59). Sebabnya: ia menentukan sama ada fasa seterusnya memakai rantai atau lookup, dan jawapannya sah walaupun hasilnya negatif. P2–P5 boleh bermula serentak kerana percuma.
## 6. Lean
Satu tuntutan baharu, kecil dan sesuai: `theory/HubInfo.lean` (sha256 `6ce6bfc3…`), Lean 4.36.0, Mathlib `fc4f59e5`. `lake env lean HubInfo.lean`: exit 0, tiada `sorry`; axiom `propext`, `Classical.choice`, `Quot.sound` sahaja.
- `response_eq_variance`: jika setiap hub menerima bukti tambahan v yang sama, cerun purata kiraan hub terhadap v = varians kiraan itu. Andaian: ruang keadaan terhingga, berat positif.
- `info_eq_variance`: (cerun)² / varians = varians, bagi varians bukan sifar. Jadi nisbah maklumat setiap sampel bebas = nisbah varians.
- `one_hub`: contoh bukan kosong, varians 1/4.
- Semakan berangka: varians daripada sampel tepat rantai 32.5, cerun × 32 = 33.1; K = 0: 4.44.
- **Tidak dibuktikan:** bukti yang tidak sama antara hub, kelajuan percampuran, latihan, kod, atau chip. `PooledLut.lean` kekal. Dakwaan lain di sini ialah statistik, jadi tidak sesuai untuk Lean.
