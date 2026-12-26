# Track F: critic bebas, Lean dan liputan CoInCo

26 Disember 2026. Semua nombor model: tepat (exact), CPU, panel DEV probe (150 pasangan, 1,179 kemunculan), jadual seed 0. Tiada THRML, tiada chip.
**ORACLE** = field dibahagi dengan identiti benar. Skrip saya membina semula baris dengan seed lain, jadi ladder ialah .776, bukan .779.

## Verdict
**Jangan bekukan pelan seperti sekarang.** Lawan paling mudah tertinggal: *shortlist jiran w, kemudian susun ikut konteks*. Tanpa label makna, latihan atau vector kedua, versi PCA-48 menyamai ladder yang diberi pembahagian makna **benar**. SENSE sahaja pula boleh dimenangi tanpa melihat perkataan w langsung.

## 1. Apa yang salah
Interval = bootstrap 95% atas pasangan. Setting shortlist dan penambahan dipilih pada separuh pasangan dan diskor pada separuh lagi. ×3 dan K bagi ladder dipilih oleh pelan pada data yang sama.

| Kaedah [measured, exact] | SENSE | TOPIC | M |
|---|---|---|---|
| **Tanpa w**, konteks sahaja, cosine guru / PCA-48 | **.673 / .685** | .151 / .223 | .412 / .454 |
| PCA-48 purata + konteks | .556 | .929 | .743 |
| **PCA-48 purata, shortlist** (tiada oracle) | **.650** | .908 | **.779** |
| Jadual spin purata + konteks | .533 | .887 | .710 |
| Jadual spin purata, shortlist (tiada oracle) | .585 | .879 | .732 |
| ORACLE ladder, 32 hub, K = 1.25 | .638 | .915 | .776 |
| ORACLE hub dikongsi, **16 hub, K = 1.25** | .638 | .912 | .775 |
| ORACLE hub dikongsi, K = 0 | .612 | .871 | .742 |
| ORACLE dua vector PCA (ingatan 2×) | .735 | .946 | .841 |

Shortlist: skor = −log(1 + exp(−β(cos(w,v) − θ_N))) + 5·cos(c,v), θ_N = cosine jiran ke-N bagi w; N = 300 dan β = 100 dipilih pada kedua-dua separuh. Grid lebih luas (N hingga 1200, β hingga 300) memberi M PCA .781 dan spin .732.
- Shortlist PCA − ORACLE ladder: M **+.003 [−.009, +.015]** (setanding). Jadual spin yang sama: **−.044 [−.057, −.031]**, jadi blok makna masih boleh bernilai pada jadual spin.

**Masalah, mengikut keutamaan**
1. **Lawan lemah.** Pelan hanya melawan penambahan linear. Shortlist ialah "DAN" yang murah pada host. Syarat C3 boleh lulus tanpa mengalahkannya.
2. **SENSE bukan ujian tentang w.** Konteks tanpa w mendapat .685, melebihi ORACLE ladder (.638). C1 (≥ .58) boleh dilulusi oleh model yang mengabaikan w. SENSE mesti dibaca bersama TOPIC.
3. **Sebahagiannya topik artikel.** Konteks diganti dengan tetingkap ≥ 100 token jauh dalam artikel yang sama: ORACLE ladder masih SENSE **.564**, dua vector PCA .589. **Garisan kill .55 boleh dilepasi dengan topik sahaja.** Bahagian setempat memang wujud: tetingkap − jauh = +.074 SENSE.
4. **Syarat yang tidak boleh gagal.** C0 "tanpa konteks = .5" ialah identiti: dua makna mendapat skor sama, jadi AUC menjadi a dan 1 − a (terukur .502 kerana 14% pasangan tidak seimbang). Ia semakan kod, bukan bukti. "K = 0 ladder tiada kesan" juga mengikut binaan (T1).
5. **Ladder belum diperlukan.** Hub dikongsi dengan rantai, separuh bilangan hub: beza M +.002, SD pasangan .015. Pelan tidak menyenaraikan lawan ini; ia hanya menguji K = 0 pada hub dikongsi. Kesan rantai pada graf yang sama: .742 → .775.
6. **Kebocoran calon kecil.** 11.3% konteks mengandungi calon benar secara literal (calon salah 1.4%). Selepas dibuang: ladder .625 / .913 / .769; susunan tidak berubah. Buang juga dalam panel akhir.
7. **Label CoInCo pernah digunakan.** Pelan berkata judgment "tidak digunakan". E1-L (`W2E_E1_LEXICAL_PROTOCOL.md`) melatih dengan judgment CoInCo dev daripada 16 daripada 20 fail sumber dan memilih dengan 4 lagi. Saya tidak menemui CoInCo dalam rekod v3, tetapi tidak mengesahkan seluruh salasilahnya.
8. **Pseudo-word terlalu mudah.** Pasangan dipilih dengan cosine < .05 dan jiran tidak bertindih. Makna sebenar lebih rapat. Lulus di sini tidak menyokong H5. [inferred]

**Bilangan pasangan mencukupi untuk C2/C3** [measured]: SD beza M ladder − hub K = 0 ialah .041, jadi 34 pasangan mengesan .02. Untuk ladder − dikocok SD .115 (261 pasangan). 300 TEST munasabah. SD ini daripada field ORACLE; field terlatih mungkin lebih bising. C4 dengan margin .01 perlu kira-kira 784 pasangan jika SD .10 dan beza sebenar 0; laporkan interval sahaja.

## 2. Lean 4
Fail: `.tmp/tracks4/F/ContextLadder.lean` (SHA-256 `9242f173…43ab9`). Perintah, dari `theory/`: `lake env lean ../.tmp/tracks4/F/ContextLadder.lean`.
Lean 4.36.0, Mathlib `fc4f59e5`. **Exit 0**, tiada `sorry`, satu amaran lemma deprecated. Setiap satu daripada lima teorem yang disemak dengan `#print axioms` hanya bergantung pada `propext, Classical.choice, Quot.sound`.

| Teorem | Pernyataan | Andaian |
|---|---|---|
| **T1** `ladder_K0_context_free` | `energy J f 0 h g t = energy J f 0 h g' t` bagi semua g, g' | sebarang M, saiz wheel, J, f, field real; graf ialah tangga a_b–d_b–a_{b+1} dan R seperti §1 pelan |
| **T2** `sameHub_eq_add` | log Z model same-t same-hub = F(η_w + η_c, Σκ_w + Σκ_c)(t), η = ½log((1+x)/(1−x)), κ = ½log(1−x²), x = tanh J·tanh h | t_i ∈ {−1, +1}; **sebarang** graf hub, K dan f |
| **T3** `two_hub_iff` | dua hub: nisbah evidence sama bagi konteks A ≠ A' **jika dan hanya jika K = 0** | A, A' > 0; D ≠ 1 |
| **T4** `shared_hub_interaction` | satu hub, K = 0: log-evidence aditif dalam (x, y) **jika dan hanya jika** x = 0 atau y = 0 | x, y, f real |
| **T5** `shared_K0_blind` | hub dikongsi K = 0: dua konteks yang sama pada setiap hub di mana calon ada evidence memberi skor sama | sebarang graf |

T2 ialah log Z; tenaga menolak rujukan yang tidak bergantung pada t. Bukti tidak meliputi floating point, sampler, latihan atau maksud bahasa. Pelan memberi R dalam bentuk sudah dijumlah; terbitan daripada wheel penuh tidak dibuktikan di sini.

**Pembetulan kepada pelan §1.** T2 betul, tetapi "tepat penambahan vector" terlalu kuat. Yang ditambah ialah *parameter*, bukan *skor*; F tidak linear (T4). Contoh 6 spin, K = 1.25 [measured]: perubahan akibat konteks bergantung pada w (SD .224 atas t, berbanding SD perubahan .291). Penambahan skor memberi 0. Jadi reka bentuk itu tidak wajar ditolak atas alasan "tiada interaksi w–c".

## 3. Bila rantai memberi lebih daripada gate?
- **Contoh balas** [proved, T5 + T3]. Konteks memberi evidence hanya pada wheel 1 (makna A) atau 3 (makna B); calon berbeza hanya pada wheel 2 atau 4. Hub K = 0 memberi skor sama bagi kedua-dua konteks. Dengan K ≠ 0 antara hub 1–2 dan 3–4, evidence berpindah dan calon betul boleh dipilih.
- **Had contoh itu** [inferred]. Ia benar bagi field *tetap*. Jika field boleh dilatih, evidence boleh diletakkan pada wheel yang sama, dan gate setempat sudah memilih. Rantai berguna dalam dua keadaan: (i) evidence setiap wheel lemah dan perlu dikumpul merentas blok; (ii) landscape perlu lembah bersama. Pada K = 0, exp(−E) ialah hasil darab wheel, jadi wheel t saling bebas; kombinasi "semua A atau semua B" memerlukan K ≠ 0.
- **Ia bukan kelebihan ke atas CPU.** Graf hub ialah rantai; CPU mengira jawapan tepat dalam O(M). Dakwaan sah ialah "rantai lawan tanpa rantai pada wheel yang sama".
- **K positif tidak menyuruh makna bersaing.** Edge sempadan blok (hub 15–16) dipotong: M .782. Ditukar kepada **−K**: SENSE .650, M .784 (+.007, SD pasangan .027) [measured, ORACLE]. Kecil, satu seed, dan sempadan dipilih dengan tangan.

## 4. CoInCo dev pada V = 5,000
`substitutes`, `substitutes_lemmatized` dan `substitute_labels` dilangkau dengan padanan kurungan: tidak dihurai, dikira atau dicetak.

| Penapis [measured] | Target |
|---|---|
| Semua (1,577 konteks) | 10,027 |
| Buang: konteks sama dengan SWORDS dev (ID atau teks) | −1,534 |
| Buang: tetingkap 4 + target + 4 perkataan terdapat dalam konteks SWORDS | −2,925 |
| Tinggal | 5,568 |
| Bentuk permukaan dalam V | 4,071 |
| Bukan 100 perkataan paling kerap | 3,754 |
| ≥ 3 perkataan konteks dalam V (±8) | **3,642** |

- 1,263 jenis perkataan; 655 ada ≥ 2 konteks, 185 ≥ 5, 52 ≥ 10. NOUN 1,520, VERB 1,262, ADJ 496, ADV 364.
- **Membuang 49 ID sahaja tidak cukup:** 49 ID sama, tetapi 201 teks konteks sama, dan banyak konteks separa bertindih.
- **Tertumpu:** satu fail (`Nathans_Bylichka.txt`) memberi 1,925 daripada 3,642 (53%). Bootstrap mesti mengikut fail sumber (20 kluster) dan perkataan; laporkan juga tanpa fail itu.
- Fail yang tidak dilatih E1-L memberi 234 target sahaja, dan ia pernah digunakan untuk pemilihan. Tiada bahagian CoInCo yang benar-benar baharu.
- Lesen: **CC-BY-3.0-US** mengikut rekod projek (`lexical_v1/attribution.txt`); tidak disemak semula dalam talian.
- 3,642 ialah **had atas**: sama ada jawapan manusia berada dalam V hanya boleh diketahui dengan membuka judgment.

## 5. Syarat dibetulkan (cadangan)
| Asal | Ganti |
|---|---|
| C0 | Tanpa konteks = semakan kod sahaja. Kekalkan dikocok dalam .5 ± .02 |
| C1 SENSE ≥ .58 | SENSE(tetingkap) − SENSE(tetingkap jauh, artikel sama) had bawah > 0. SENSE tidak dibaca seorang diri: peranan w diuji oleh C3 |
| C2 | Hub dikongsi K = 0 dilatih, dengan skala dan bias sendiri. Tambah hub dikongsi 16 hub K = 1.25: jika ladder tidak menang, **guna graf kecil** |
| C3 | M − M **shortlist, jadual sama** ≥ .02, had bawah > 0. Shortlist PCA-48 wajib dalam jadual utama; jika ia menang atau seri, tajuk berkata begitu |
| H1 kill .55 | Berhenti jika purata 3 seed M ≤ shortlist jadual spin yang sama (.732 di sini), atau SENSE tidak melebihi tetingkap jauh |
| C4 | Laporkan interval; bukan syarat setanding pada 300 pasangan |

## 6. Satu semakan seterusnya
**Skor field terbaik tanpa label daripada A dan G pada panel C** terhadap: shortlist jadual spin sama, shortlist PCA-48, hub dikongsi 16 hub K = 1.25, dan tetingkap jauh. Kos USD 0. Jika kedua-duanya ≤ shortlist jadual sama, berhenti sebelum Modal.
Hipotesis pesaing terkecil: konteks hanya menyusun semula jiran w yang sedia ada; tiada blok makna diperlukan.

**Belum disahkan:** keputusan pada panel C, field terlatih, lebih daripada satu seed jadual, sampel THRML, polisemi sebenar.
Skrip dan log: `.tmp/tracks4/F/{audit,shortlist,shortlist_wide,coinco}.{py,log}`. Fail Lean perlu disalin ke `theory/` oleh sesi utama jika mahu di-commit.
