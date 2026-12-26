# Pelan: konteks ayat mengubah energy landscape perkataan

26 Disember 2026. **Pelan sahaja, belum beku.** Tiada latihan, commit atau kos. Simulator THRML, bukan chip.
Label: [Ukur] = nombor probe pelan ini (tepat, CPU, seed 0, DEV); [Bukti] = terbitan matematik; [Inferens] = belum diuji.
Skrip probe: `.tmp/tracks4/plan/{probe,probe2,probe3}.py` (jalankan melalui `.tmp/tracks3/slot.sh`; `probe.py` juga menerima `enum`).

**Objektif.** Tunjukkan bahawa ayat mengubah lembah tenaga perkataan yang sama melalui coupling hub, dengan ketepatan yang tidak dicapai oleh penambahan vector pada jadual yang sama.

## 1. Model: tangga hub (ladder)
Perkataan w, konteks c (field g_c = purata berpemberat idf bagi field jiran; **dikira oleh host**), calon v atau corak spin t.
Rantai 32 hub, berselang-seli: hub genap `a_b` melihat (w, konteks), hub ganjil `d_b` melihat (w, t). 16 wheel lama digandakan, field w ditulis dua kali.

    R_b(h, x) = prod_{i dalam b} (1 + tanh J · tanh h_i · x_i)
    u(a_b) = f + log R_b(h_w, tanh g_c)        u(d_b) = f + log R_b(h_w, t)
    E_{w|c}(t) = −[ log Z_K(u) − log Z_K(u dengan R(d_b) = 1) ]
    S(v|w,c) = −log-purata = log mean_{t~v} exp(−E_{w|c}(t)) = log Z_K(u, t→tanh g_v) − log Z_K(u, tiada v)

Graf: c = 3, M = 32, D = 96 slot, 543 spin, 830 edge (dikira daripada formula 5·96+32+31 dan 24·32+2·31), J = 1, K = 1.25, degree maksimum dijangka 8. Kod `rw.graph(3, 2, 32, K)` dan `hub_reads` sepatutnya menerimanya tanpa ubah; **certificate Z1 bagi M = 32 belum dijalankan**.

**Apa yang coupling buat**
- [Bukti] ∂²(−E)/∂u(a_b)∂u(d_b') = Cov([a_b=+1], [d_b'=+1]). Konteks sampai ke t hanya melalui kovarians hub.
- [Bukti] K = 0: Z terurai, jadi E_{w|c} = E_w **tepat**; ayat tiada kesan. J = 0: R = 1, landscape rata.
- [Ukur] Enumerasi D = 6 (4 hub, 64 corak): kod lawan jumlah semua keadaan hub, ralat ≤ 3.2e-7; identiti evidence padan kepada 5 tempat perpuluhan. Beza maksimum E antara dua konteks: 0.0000 (K = 0), 0.0585 (K = 1.25). E = 0 apabila J = 0.
- [Bukti] Penambahan vector: S(v|w,c) − S(v|w,c') = (c − c')·v, tidak bergantung pada w. Di sini ia bergantung pada w melalui R_b(h_w, g_c).
- Hanya 7% varians perubahan itu bukan "tilt" (jumlah spin tunggal) dalam contoh enumerasi. **Jangan dakwa konteks mengubah bentuk secara besar**; dakwaan yang sah ialah tilt itu dipilih oleh interaksi w–c.

**Reka bentuk yang ditolak: konteks pada t dan hub yang sama.** [Bukti + Ukur, 4e-16] −E = F(η_w + η_c, κ_w + κ_c), η_i = atanh(tanh J tanh h_i), κ_b = ½ Σ log(1 − tanh²J tanh²h_i). Ia **tepat penambahan vector** (64 nombor) diikuti satu fungsi. Tilt g_c·t juga ditolak: E_{w|c} − E_{w'|c} tidak berubah oleh konteks.

**Kaveat jujur.** "K = 0 gagal" benar *mengikut binaan* ladder, jadi ia bukan bukti manfaat. Lawan sebenar ialah gate tanpa rantai: **hub dikongsi, K = 0** (konteks dan calon pada hub yang sama), dan gate yang dikira host.

## 2. Probe sifar latihan: sudah dijalankan
150 pseudo-word (dua perkataan tidak berkaitan digabung), 1,179 kemunculan dalam `tok_dev`. Calon: 10 jiran guru bagi makna benar, 10 bagi makna lain, 10 jiran perkataan konteks. **SENSE** = AUC benar lawan makna lain; **TOPIK** = AUC benar lawan perkataan yang hanya padan konteks; **M** = purata.

| Field w | Kaedah | SENSE | TOPIK | M |
|---|---|---|---|---|
| Purata dua field | tanpa konteks | .502 | .912 | .707 |
| | + konteks (λ = .25, terbaik) | .548 | .876 | .712 |
| | PCA-48 + konteks (λ = .25) | .555 | .930 | .743 |
| | ladder K = 1.25 | **.503** | .907 | .705 |
| **Wheel dibahagi dengan tangan**, 8 + 8 bersebelahan | + konteks (λ = .25) | .567 | .836 | .702 |
| | hub dikongsi K = 0, konteks ×3 | .606 | .868 | .737 |
| | host gate dua blok (β = 2) | .651 | .883 | .767 |
| | **ladder K = 1.25, konteks ×3** | **.641** | .918 | **.779** |
| | ladder, konteks dikocok | .494 | .909 | .702 |
| Wheel dibahagi berselang | ladder K = 1.25, ×3 | .531 | .842 | .686 |
| Dua vector penuh (jadual 2×) | spin β = 2 / PCA β = 5 | .673 / .749 | .900 / .945 | .786 / **.847** |

**Bacaan**
1. Jadual sekarang **tidak boleh** digunakan terus: konteks hampir tiada kesan (.503). Makna tidak terasing mengikut wheel.
2. Mekanisme mempunyai kapasiti: jika setiap makna duduk pada blok wheel bersebelahan, ladder mengalahkan penambahan (+.078) dan hub tanpa rantai (+.042). Rantai membantu blok bersebelahan dan merosakkan susunan berselang.
3. Ladder cuma +.012 atas host gate dua blok, dan **kalah** kepada dua vector PCA setiap perkataan (−.068). Pembahagian tangan menggunakan identiti benar; ×3, λ dan β dipilih pada data yang sama. Ini kapasiti, bukan keputusan.

Jadi soalan penentu ialah **bolehkah latihan tanpa label menemui blok itu?** Kerja lama memberi amaran: `SENSE_GATE_STAGE1` gagal 0/3 (C) dan 1/3 (D), pseudo-word k-means lemah, WiC .55–.58 tidak berbeza daripada .5.

## 3. Hipotesis
| | Hipotesis | Ditolak jika |
|---|---|---|
| H1 | Latihan tanpa label menemui blok makna | SENSE exact < .55 pada DEV, atau ketulenan blok tidak melebihi konteks dikocok |
| H2 | Rantai membentuk blok, bukan sekadar menghantar isyarat | hub dikongsi K = 0 **yang dilatih sendiri** ≥ ladder |
| H3 | Ia bukan penambahan vector | ladder ≤ penambahan terbaik (λ pada DEV), jadual sama |
| H4 | Sampel THRML memadai | sampel / tepat < .90 |
| H5 | Berlaku pada polisemi sebenar | tiada beza daripada konteks dikocok pada CoInCo dev |

## 4. Latihan
**Isyarat (tanpa label).** Bagi satu kemunculan w, belah jiran kepada dua: petunjuk c dan sasaran v⁺. Negatif v⁻: separuh dari kemunculan **lain** bagi w yang sama (memaksa makna berasingan), separuh noise. Guru tidak memilih makna.

**Peraturan integer sedia ada tidak boleh dipakai terus.** [Bukti] Ia meminimumkan −log P(semua hub = label): ralat hub ialah (bacaan − 8), jadi wheel yang *tidak* setuju ditolak paling kuat supaya setuju. Itu mencampurkan makna. Gantinya, naikkan S(v⁺|w,c) − S(v⁻|w,c); log Z tanpa v terbatal:

    Δh = + bacaan_hub(c, v⁺) × (kiraan on − off)⁺  −  bacaan_hub(c, v⁻) × (kiraan on − off)⁻

Bacaan 0–8 kini **menjadi pemberat** (wheel yang aktif belajar), masih integer, tiada scalar ralat. Dua fasa bebas, bukan satu. Fungsi ini tidak terbatas atas, jadi perlu clip field atau margin; Track A memilih.
**Mula.** Field pseudo-word: **nombor rawak**. Field perkataan lain: jadual distilled sampel seed 0–2, **beku** pada mulanya, dilabel "warm start distilled". Field A dan B asal tidak boleh disalin; A dan B dibuang daripada petunjuk dan calon.

## 5. Lawan wajib
(a) tanpa konteks; (b) penambahan, jadual sama, λ pada DEV; (c) PCA-48 + penambahan; (d) host gate dua blok, field sama; (e) hub dikongsi K = 0, dilatih sendiri; (f) ladder dilatih dengan konteks dikocok; (g) dua prototaip setiap perkataan (gaya MSSG) dilatih atas kemunculan yang sama, spin dan PCA; (h) SGNS dot product dilatih atas triple yang sama. (g) dilaporkan dengan ingatan 2× dinyatakan.

## 6. Penilaian
**Utama: pseudo-word, label diketahui tanpa manusia.** 25,051 artikel TRAIN dalam `split.json`; garisan SGNS hanya men-tokenise 12,000 yang pertama, jadi kira-kira 13,000 belum digunakan olehnya. Latih atas artikel lama; DEV dan TEST daripada artikel baharu berasingan (hash). Pasangan DEV dan TEST tidak berkongsi perkataan. Kaveat: guru `sgns300` dan v1–v4 pernah melihat WikiText; v3 tidak disahkan. Calon ialah jiran Google News **dan**, dilaporkan berasingan, perkataan asal A lawan B.
**Saiz.** [Ukur] SD beza M berpasangan ialah .04–.12. Untuk mengesan .02 dengan kuasa 80%: (2.8 × .10 / .02)² ≈ 196 pasangan. Guna **300 pasangan TEST, 100 DEV**, ≥ 8 kemunculan setiap makna. Unit bootstrap ialah pasangan, bukan kemunculan. Laporkan juga nisbah kekerapan 50:50 lawan condong (dahulu gagal pada 70:30).

**Sekunder: label manusia (sejarah mengikut nota; tiada label dibuka untuk pelan ini)**
| Set | Status |
|---|---|
| CoInCo dev | Hanya metadata diaudit, judgment tidak digunakan. 1,570/1,577 konteks berkongsi sumber dengan SWORDS dev; buang 49 ID bertindih. **Pilihan sekunder.** Tidak bebas sepenuhnya |
| SWORDS dev | Label sudah digunakan berulang kali; deskriptif sahaja. Test tidak dimuat turun |
| WiC validation | Diskor sekurang-kurangnya dua kali (167/638 layak); deskriptif sahaja. Test tidak dibuka |
| ALaSca | Hanya entry train dibaca; label silver automatik, bukan manusia. dev/test tertutup |
| TWSI | Train/validation sudah digunakan; tiada dalam `data/` |
| EWT dev | Korpus tanpa label makna; sudah digunakan untuk retrieval |

Kekal tertutup: SemCor, holdout, GATE, PW-EVAL, `judge_test_*`, `tok_test`/`stream_test`.

## 7. Draf syarat (dibekukan selepas swarm, sebelum TEST dibina)
| Syarat | Lulus jika (had bawah = bootstrap 95% atas pasangan; purata 3 seed) |
|---|---|
| C0 sah | tanpa konteks SENSE dalam .5 ± .01; konteks dikocok semasa skor dalam .5 ± .02 |
| C1 konteks | SENSE ≥ .58, dan ladder − dikocok had bawah > 0 setiap seed |
| C2 rantai | M ladder − M hub dikongsi K = 0 (dilatih): had bawah > 0 |
| C3 bukan penambahan | M ladder − M penambahan terbaik ≥ .02, had bawah > 0 |
| C4 host gate | M ladder − M host gate dua blok: had bawah > −.01 (setanding); menang hanya jika > 0 |
| C5 sampling | (SENSE − .5) sampel / tepat ≥ .90, had bawah ≥ .80 |
| C6 lembah | descent spin tunggal dari permulaan sama: makna lembah terendah (calon terdekat) betul lebih kerap daripada konteks dikocok, had bawah > 0 |
| C7 dua prototaip | dilaporkan; jika menang, **tajuk mesti berkata begitu** |

C0, C1, C2, C3, C5, C6 menentukan LULUS. C4 menentukan sama ada coupling memberi lebih daripada CPU.

## 8. Swarm: 6 track, 30 minit setiap satu
Peraturan sama seperti `scale3_tracks/BRIEF.md` (slot.sh, 2 job, < 700 MB, tiada Modal, commit, muat turun atau spawn). Tulis hanya dalam `.tmp/tracks4/<X>/` dan `notes/scale4_tracks/TRACK_<X>.md`. Sebelum panel C siap, guna panel DEV dalam `probe.py`.

| Track | Satu soalan | Deliverable | Input dan kawalan | Jangan buat |
|---|---|---|---|---|
| **A Resipi** | Bolehkah gradient tepat menemui blok makna daripada rawak? | satu resipi (lr, clip, K, skala konteks, nisbah negatif), SENSE/M, ketulenan blok, 3 seed | `tok_train`, pseudo-word DEV; konteks dikocok; K = 0 hub dikongsi | sampler, lawan vector |
| **B Sampler** | Adakah kiraan THRML pada M = 32 memberi gradient §4 yang tidak bias? | slope dan korelasi lawan tepat, warm-up/gap, saat setiap juta triple, certificate Z1 M = 32 | `big.hub_reads`, `rw.graph`; ulang M = 16 sebagai rujukan | memilih lr |
| **C Panel** | Bolehkah set pseudo-word bersih dibina? | skrip dan manifest DEV; skrip TEST **tidak dijalankan**; semakan kebocoran; kiraan saiz | artikel ke-12,001 dan seterusnya, `vocab.npz`, Google News | menskor model |
| **D Lawan** | Seberapa kuat lawan terbaik yang murah? | jadual (b), (c), (d), (g), (h) dengan λ/β dipilih pada separuh DEV, diskor pada separuh lagi | field yang sama dengan A apabila ada | mengubah model spin |
| **E Lembah** | Apakah takrif "lembah" yang boleh gagal? | kod C6, bilangan minimum, bahagian bukan tilt; contoh `bank` pada jadual sekarang walaupun negatif | field bahagi tangan, field purata, K = 0, dikocok | melatih; memilih contoh cantik |
| **F Critic + label manusia** | Apa yang salah dengan pelan ini, dan bolehkah CoInCo dev digunakan? | Lean: K = 0 ⇒ tiada kesan konteks, dan identiti (η, κ); liputan CoInCo pada V = 5,000 **tanpa membaca judgment** | nota ini, `research-lean-*`; Opus | membuka label |

## 9. Peringkat, kos, berhenti
| Peringkat | Kerja | Kos anggaran |
|---|---|---|
| S0 | Probe sifar latihan | siap, USD 0 |
| S1 | Swarm A–F | USD 0 |
| S2 **penentu** | Resipi A diulang bersih: 100 pasangan DEV, tepat, 3 seed | USD 0 (laptop) |
| S3 | Bekukan protokol, rajah graf, model record, commit; bina TEST | USD 0 |
| S4 | THRML di Modal T4: ladder ×3, hub dikongsi K = 0 ×3, dikocok ×1, J = 0 ×1; 1 juta triple. Dua fasa bebas dan graf 2× memberi kira-kira 4× kos setiap contoh | ~USD 0.05–0.10 setiap lengan, jumlah ≤ USD 1 |
| S5 | Buka TEST sekali; kemudian CoInCo dev sekali jika C1–C3 lulus | USD 0 |
| S6 | Hanya jika lulus: 5,000 perkataan sebenar, field w dilatih dalam ayat | ≤ USD 2, protokol baharu |

Had keras USD 5, timeout setiap container, ≤ 9 GPU. AGENT.md meminta anggaran dan "ya" bagi setiap run berbayar; sesi utama perlu memastikan kebenaran pengguna meliputi S4.
**Pilihan berasingan (tidak dicadangkan sekarang):** encoder ayat `sentence-transformers/all-MiniLM-L6-v2` (~90 MB, Apache-2.0; sahkan dahulu) dalam container sebagai guru konteks. Ia menukar dakwaan kepada distill konteks.

**Berhenti (kill).**
- S2: SENSE < .55 pada purata 3 seed selepas **paling banyak 3 resipi** → idea "makna muncul sendiri dalam blok wheel" ditolak. Jangan tala lagi.
- S2: SENSE lulus tetapi hub dikongsi K = 0 ≥ ladder → coupling rantai tidak diperlukan; laporkan dan berhenti.
- S2: M ladder < M penambahan → jangan ke Modal.
- S4: C5 gagal → satu pembaikan sampler sahaja, kemudian berhenti.
- Fallback selepas kill: dua blok ditetapkan oleh k-means konteks pada host. Itu host mencari makna dan spin hanya memilih; label begitu.

## 10. Risiko
- Penyelesaian buta-makna mempunyai loss rendah (berlaku dalam Stage 1). Pantau ketulenan blok, bukan loss.
- Topik, bukan makna: pseudo-word lebih mudah daripada `bank`, dan TOPIK mengawal hanya sebahagian.
- 32 hub pada K = 1.25 mungkin bercampur lebih perlahan; bias sampler belum diukur.
- Dua blok sahaja: perkataan 3+ makna atau makna 90:10 mungkin gagal. 24 dimensi setiap makna mengurangkan mutu statik.
- Konteks dipurata oleh host ialah operasi vector biasa; nyatakan dalam setiap laporan.

## 11. Dakwaan
**Boleh, jika lulus:** "Dalam simulator, ayat mengubah landscape perkataan melalui coupling hub; tanpa K kesannya tepat sifar, dan pemilihan makna pseudo-word mengatasi penambahan vector pada jadual yang sama."
**Tidak boleh:** "lebih baik daripada embedding kontekstual/BERT", "memahami polisemi" (jika hanya pseudo-word lulus), "spin menemui makna dari kosong" (jadual asas distilled), "mustahil bagi CPU" (CPU boleh mengira formula ini), atau apa-apa tentang chip, kelajuan dan tenaga joule.
