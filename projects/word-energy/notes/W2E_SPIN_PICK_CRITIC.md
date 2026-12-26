# Critic: keputusan S (spin membaca pilihan lembah) dan langkah seterusnya
26 Disember 2026, critic Opus. Tiada commit, Modal, muat turun atau data terlarang. Simulator THRML, bukan chip.
[Ukur] = dikira semula di sini. [Ukur-post] = diagnostik **selepas** TEST dibuka, bukan gate. [Bukti] = Lean. [Inferens] = tafsiran.
Skrip: `.tmp/tracks4/critic3/{a,b,d,enum}.py`, `Read.lean`.
## Keputusan
**Nombor sah dan S kekal LULUS. Dakwaan perlu dikecilkan:** bacaan itu ialah dot product tanh(h)·tanh(g) yang dibaca dengan noise. Ia bukan landscape rantai, dan coupling tidak memberinya ketepatan tambahan. Pada mutu M, bacaan ini tidak dapat dibezakan daripada satu baris. **Garisan saintifik "ayat + dua lembah" patut berhenti dan ditulis.** Langkah seterusnya: pakej embedding, dengan satu ujian keluaran yang boleh gagal.
## 1. Kira semula [Ukur]
| Gate | Dilapor | Bootstrap saya | Resample seed juga |
|---|---|---|---|
| B1 | +.046 [.041, .052] | +.0465 [.041, .052] | [.040, .053] |
| B2 | +.023 [.017, .030] | +.0234 [.017, .030] | [.016, .032] |
| B3 | +.037 [.031, .044] | +.0372 [.031, .044] | [.029, .045] |
| A1 | 1.034 [1.016, 1.053] | 1.034 [1.016, 1.054]; seed 1.040, 1.019, 1.044 | – |

- **Dari kiraan mentah:** seed 0 dijalankan semula dengan sampler THRML dan key yang sama (pilihan 1,024 sweep, skor 256). U setiap perkataan sama tepat dengan fail (beza maksimum 0). Seed 1 dan 2 tidak dijalankan semula.
- B2 lebih besar bagi kluster sebenar daripada kluster rawak: +.019 [.011, .027]. Ini sokongan tambahan yang baik.
## 2. Audit
| Soalan | Jawapan |
|---|---|
| Leakage | Tiada ditemui. Perkataan sasaran tiada dalam mana-mana tetingkap (0). Artikel latihan dan skor berasingan. 75 daripada 4,800 ayat skor (57 perkataan) sama dengan satu tetingkap latihan, mungkin teks templat; kesan membuangnya tidak diukur |
| TEST-2 benar-benar baharu? | Hampir. 0 bertindih dengan DEV, TEST R dan panel. **5 perkataan pernah diskor dalam RAW-C** (pushed, served, movement, cold, crossed). Tanpa lima itu B1 = +.0466. Ayat "belum pernah digunakan" mesti dibetulkan. Artikel sama; tiada tetingkap skor yang sama dengan TEST R |
| Urutan | Protokol di-commit 21:14:07; `rword_test2.npz` ditulis 21:14:35 |
| Pilihan dari kiraan? | Ya. Sepadan dengan bacaan tepat dalam 96.5% ayat (seed 0) |
| Seri | Pilihan: 1 daripada 4,800, pergi ke lembah 1. Skor: .1% perbandingan, dikira .5. Tiada kesan |
| A1 adil? | Bukan ujian "spin lawan formula". Dua perkara berubah: field bergred lawan tanda sahaja, dan tiada bias kedalaman. Banding dengan bacaan yang sama: THRML .691, jangkaan tepat .692, dot biasa tanpa spin .693 [Ukur-post]. Jadi sampel **mengekalkan** skor, bukan menambahnya |
| Kawalan coupling 0 | Betul sebagai semakan kod, tetapi **mesti lulus melalui pembinaan**: tanpa coupling, a dan b tidak nampak s atau t [Bukti]. Ia tidak menunjukkan coupling itu perlu |
## 3. Adakah coupling penting semasa membaca?
**Enumerasi 32 keadaan, satu kumpulan (s, t, a, b, c):** E[b − a] = −.42683 + .28947·tanh(h)·tanh(g), ralat ≤ 6e-16 bagi 200 field rawak. Spin c dipilih supaya P(s, t) kekal **bebas tepat**: P(s)·P(t). Coupling hanya menukar "s = t" kepada kiraan.
[Ukur-post] TEST-2, U purata 3 seed:

| Bacaan | U |
|---|---|
| Spin berganding, THRML 1,024 / 256 sweep | .5465 |
| Jangkaan tepat bacaan itu | .5486 |
| **Spin tanpa coupling, host membanding bit s dan t, 1,024 / 256 sampel bebas** | **.5498** |
| Sama, 64 / 16 sampel | .5429 |
| Cosine biasa, tiada spin | .5490 |

Tanpa coupling, 1/16 sampel hampir cukup. Nilai coupling di sini ialah **kemudahan perkakasan** (tiada XNOR, iaitu perbandingan bit, di host), bukan ketepatan. Penjimatan kerja belum diukur.
## 4. Dua penemuan yang mesti masuk nota [Ukur-post]
1. **M bacaan spin tidak dapat dibezakan daripada satu baris:** .707 lawan .700, beza +.007 [−.005, +.018] (seed 0; satu baris hanya ada seed 0). Ia kalah kepada formula lembut (−.028 [−.033, −.022]) dan, dalam nama betul, kepada dua vector jadual spin (−.041 [−.049, −.033]). Pilihan keras menaikkan SENSE (.622 → ~.68) tetapi menurunkan TOPIC (.847 → ~.75).
2. **U tidak memerlukan perkataan, malah lembah merosakkannya.** Jadual spin: konteks .648; + lembah ×.25 / .5 / 1 = .646 / .639 / .622. PCA-48: konteks .692, dua vector .577. Dua vector PCA tiada dalam `result_s.json`; ia juga menang (.577 lawan .546).
## 5. Lean
Semakan yang sesuai: dalam satu kumpulan, bacaan apabila s = t lebih besar daripada apabila s ≠ t. **Siap.** `Read.lean`, `lake env lean` dari `theory/`: exit 0, tiada `sorry`, axiom `propext, Classical.choice, Quot.sound`. SHA-256 `97835239…f20ed`.
- `read_agree_gt_disagree`: J ≠ 0, A > 0 ⇒ (tanh(J(s+t)−A) − tanh(J(s+t)+A))/2 lebih besar bagi s = t.
- `read_zero`: J = 0 ⇒ bacaan sama bagi semua s, t.
Tidak dibuktikan: pemetaan 32 keadaan kepada formula itu (disemak secara nombor sahaja), sampler, makna.
## 6. Pembetulan wajib pada `W2E_SPIN_PICK_RESULT.md`
1. "300 perkataan belum pernah digunakan" → "295 baharu; 5 pernah diskor dalam RAW-C".
2. Tambah: "Bacaan = dot product tanh dengan noise. Tanpa coupling, host yang membanding bit mendapat U yang setara (.550 lawan .546)."
3. Tambah: "M .707 lawan satu baris .700: beza tidak dikesan (seed 0)", dan dua vector PCA .577 pada U.
4. Kawalan coupling 0: tulis "semakan kod, lulus melalui pembinaan".
5. "Pilihan host boleh diganti oleh spin" → "**skor** pilihan dibaca dari spin; perbandingan akhir dan k-means kekal pada host".
## 7. Langkah seterusnya: pakej, bukan resipi baharu
**Mengapa berhenti.** Selector tersekat, menolak field gagal, konteks sahaja menang pada nama, U dan RAW-C, dan M bacaan spin ≈ satu baris. Merapatkan jurang kepada dua vector (lebih pasangan, D = 96) paling baik memberi **seri dengan vector biasa**. Mengalih k-means ke spin: Pelan 2 mengukur .61–.63 lawan ~.76 host. Kedua-duanya tidak mengubah kesimpulan [Inferens].
**Apa yang pengguna dapat:** 5,000 perkataan, setiap satu dengan energy landscape Ising; perkataan yang **layak** mendapat dua lembah yang dipilih oleh ayat. Ini "landscape setiap perkataan yang bertindak balas kepada ayat", belum "memahami makna" setanding vector biasa.
### Protokol P (draf; bekukan sebelum kod menyentuh data)
- **Baris:** resipi beku S, K = 1.25, seed 0, semua perkataan rank ≥ 300 dengan ≥ 500 konteks latihan. Latih dalam kumpulan 300 perkataan supaya larangan pasangan kekal sama.
- **Bilangan lembah setiap perkataan (satu-satunya perkara baharu):** tahan 20% artikel **latihan**; kira U perkataan itu di situ dengan baris daripada 80% lagi. Dua lembah jika U − .5 > τ, jika tidak satu baris. τ dipilih sekali daripada {0, .02, .04} pada DEV-3.
- **Data:** masih ada 828 perkataan bahagian DEV dan 2,228 bahagian TEST yang tiada dalam panel, prereg, R, S atau RAW-C (sebelum tapisan bilangan ayat). DEV-3 = 200, TEST-3 = 600 pertama mengikut hash. Artikel skor **sama**, mesti dinyatakan. TEST-3 dibuka sekali.

| Gate | Lulus jika (bootstrap atas perkataan, bacaan dari kiraan spin) |
|---|---|
| P1 | Perkataan layak: U − .5 ≥ .04, had bawah > 0 |
| P2 pemilihan berguna | U(layak) − U(tidak layak, dua lembah juga), had bawah > 0 |
| P3 makna | Layak: U − U(kluster rawak) dan U − U(jauh), kedua-dua had bawah > 0 |
| P4 tidak merosakkan makna statik | Spearman dengan cosine guru, purata dua lembah / satu baris jadual ≥ .90 |
| P5 pakej | Folder baharu, satu arahan: hash sama, contoh sama, semua had tertulis dalam model card |

- **Lapor tanpa gate, dalam jadual utama:** konteks sahaja, dua vector PCA, cosine tanpa spin, spin tanpa coupling.
- **Kos:** log S: 6 lengan × 600 baris = USD .16. ~9,400 baris + kluster rawak + baris 80% ≈ USD .6–1.0 [Inferens]. **Had keras USD 3.** Bacaan di laptop.
- **Kill:** DEV-3 gagal P1 atau P2 bagi semua τ → keluarkan **satu baris setiap perkataan**; dua lembah menjadi demo berlabel, TEST-3 tidak dibuka. TEST-3 gagal → sama, tiada resipi kedua. Berhenti jika NaN, sampel / tepat < .90, atau kos > USD 3.
- **Video selepas P:** 480p, suara dahulu. Perkataan contoh dipilih oleh hash daripada yang layak, dengan sekurang-kurangnya satu kegagalan. Tunjuk jadual lawan. Jangan kata "chip" atau "lebih baik daripada Word2Vec".
- **Muat naik** hanya jika pengguna meminta; semak lesen guru dahulu.
### Bila membuka semula garisan ini
Hanya jika ada tugas yang memerlukan perkataan **dan** ayat, dan dua lembah mengalahkan satu baris serta konteks + satu baris pada DEV. Bukan dengan menala U atau M sekali lagi.
## 8. Belum disahkan
Seed 1–2 dari sampel mentah; satu baris pada seed 1–2; kesan 75 tetingkap serupa; bil Modal; lesen guru; kerja host sebenar; sebarang chip. Ambang P (.04, .90) ialah pilihan critic. §3–§4 dilihat selepas TEST dibuka.
