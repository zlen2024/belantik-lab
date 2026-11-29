# Sintesis jalur anchor → prior (Pindaan 17–22, D17a, D19, D19b)

Tarikh: 29 November 2026. Branch `sense-mechanism-gate`. Dikemas kini selepas ulasan Terra (`TERRA_SYNTHESIS_REVIEW.md`, HEAD `b95e6ee`). Dakwaan sebab-akibat dilembutkan, dan label serta kiraan dibetulkan.

Nota ini meringkaskan dan tidak menggantikan rekod asal:
- [SENSE_MECHANISM_GATE_PROTOCOL.md](SENSE_MECHANISM_GATE_PROTOCOL.md) (spec beku);
- [ISING_B_RESULTS.md](ISING_B_RESULTS.md) (keputusan, pindaan critic, pembetulan);
- ulasan Terra dan critic yang dipautkan di bawah.

Semua kerja ialah **rujukan klasik** (float64, enumerasi tepat): CPU tempatan atau kontena CPU Modal (`remote_simulator`). Tiada THRML, Torx atau cip. SemCor dan holdout tidak disentuh.

## 1. Soalan asal dan jawapannya

**Soalan.** P16 menunjukkan IB2 dari kosong lulus R3 sintetik apabila setiap sense 50:50 disalin ke center tambahan. Critic mencadangkan mekanisme **anchor satu-sense**. Dua soalan menyusul:
- Adakah anchor perlu tulen?
- Adakah mekanisme ini menerangkan kejayaan IB pada R4 pseudoword?

**Jawapan ringkas [Inferens]** (dikemas kini selepas `TERRA_SYNTHESIS_REVIEW.md`).
- **Prestasi mixed sangat sensitif kepada pembelajaran prior.** Prestasi mixed, dan sebahagian besar jurang pure − mixed dalam sintetik, berubah dengan intervensi global pada pembelajaran prior selector π.
  - Runaway prior ialah penjelasan yang disokong. Bahagian sebab-akibat khususnya, termasuk prior center sasaran berbanding laluan gradient dan keadaan Adam, belum diasingkan.
  - Pengurangan jurang .414 → .133 (≈ 68%) di bawah P20 ialah perbandingan deskriptif, bukan pecahan yang dimediasi.
- Jadual prior tanpa oracle, iaitu **warm-up**, memberi kesan yang sama dan berulang pada generator baharu.
- **Pada estimand P22,** warm-up serasi dengan kesetaraan praktikal AUC dalam ±.03 pada pw3b. Manfaat besar seperti dalam sintetik tidak kelihatan, tetapi perubahan kecil atau kesan pada ukuran atau populasi lain masih mungkin.
- **Kajian ini belum membuktikan** bahawa anchor atau runaway prior menerangkan kejayaan R4. P22 menguji warm-up, bukan intervensi anchor. D19 dan D19b hanya mengukur profil korpus, bukan sama ada IB menggunakan calon tersebut.

## 2. Garis masa dan verdict beku

| Langkah | Soalan | Verdict beku | Angka utama [Ukur] |
|---|---|---|---|
| P17 | Anchor tulen lawan bercampur (sintetik) | `purity_needed` | IB2s pure .990, p75 .888, mixed .575; Δ +.414 (5/5) |
| D17a | Indeks anchor dalam pw3b (diagnostik) | tidak bermaklumat | Median `I_null` .85 (50:50), .73 (70:30), dan 3.96 bagi satu sasaran 90:10; 16/45 sasaran layak |
| P18 | Selector center tambahan dibekukan (κ = π = 0) | `gap_persists_frozen` | fx pure .990, mixed .521; Δ +.468 |
| D19 | Kontras anchor dalam PW-TRAIN (diagnostik) | bacaan beku "seperti anchor tulen" (dikecilkan oleh critic) | R > 1 pada 27/45; ρ(R, AUC IB2s) −.11, n = 44 |
| D19b | Alat ukur dibaiki (tiga hala, Modal) | `alat_sah` (V1 0/0) | "Separa, setara p75" (R3 .42/.29/.52); dikesan dalam artikel 9/29 (null bermaklumat sahaja); ρ(R3, IB2s − B2) +.17, n = 32, eksploratori. Estimand berbeza daripada D19. |
| P19 | Kredit soft lawan hard (MSSG) | `hard_breaks_pure` | Hard pure .70; mixed tiada keuntungan |
| P20 | π = 0 pada semua center (oracle) | `prior_runaway_supported` | Mixed .575 → .856 (5/5); kos 90:10 −.13 hingga −.15 |
| Diag. R4 | Adakah prior R4 lari? (post hoc) | — | 50:50 ≈ .60; 90:10 kurang condong (.57 lawan .87) |
| P21 | Warm-up π (3000 update), generator baharu | `nonoracle_prior_works` | Mixed .567 → .841 (5/5); 98% manfaat oracle; kos 90:10 −.025 |
| P22 | Warm-up pada R4 pw3b | `warm_equivalent_r4` | Warm .579 lawan IB2s .583; Dw −.0035 [−.010, +.003] |

## 3. Apa yang kita tahu sekarang

1. **[Ukur] Dalam sintetik, IB2 dengan objective LOO asal membiarkan prior π lari pada center 50:50 bercampur.** Skew |σ(π) − .5| ialah .37–.38, dan **disertai** penggunaan komponen minoriti yang rendah (≈ .09). [Inferens] Hubungan sebab-akibat skew → collapse belum diuji secara langsung.
2. **[Ukur] Membekukan π pada semua center memulihkan mixed.** Ia berlaku sama ada sepanjang latihan (P20, oracle) atau hanya separuh pertama (P21, tanpa oracle). Keputusan ini berulang pada lima generator baharu.
3. **[Inferens] Verdict beku P17 dan P18 kekal sah, tetapi intervensinya berlainan.**
   - P17 mengubah pengagihan window ke center tambahan.
   - P18 membekukan κ dan π pada center tambahan sahaja.
   - P20 dan P21 membekukan π pada semua center.

   Penurunan jurang .414 → .133 ialah perbandingan P17 lawan P20, bukan pengukuran semula P18. Bahagian yang disumbang oleh ketulenan anchor belum dikuantifikasi secara kausal. Baki .13 boleh melibatkan profil marginal cue, optimisasi atau parameter bersama. p75 lulus 5/5 dalam P17 dan P18, jadi ketulenan 100% tidak diperlukan.
4. **[Ukur] Arm hard tidak membantu**, sama ada dengan prior bebas (P19) atau dikawal (P20: −.20 lawan LOO-π0). [Inferens] Perbandingan dengan LOO melibatkan objective yang berbeza, jadi ia tidak mengasingkan hard lawan soft sahaja.
5. **[Ukur] Dalam pw3b, median prior IB tidak menunjukkan runaway besar seperti dalam sintetik, dan warm-up serasi dengan kesetaraan praktikal AUC (P22).** IB2s .583, IB2s-warm .579 dan B2 (guru) .580 pada 50:50.
   - CE held-out-cue warm sedikit lebih baik (−.002, CI [−.0033, −.0006]).
   - `σ(π)` ialah prior, bukan bahagian posterior, dan hanya checkpoint akhir yang diperiksa.
6. **[Ukur] Alat ukur anchor tiga hala (D19b) terkalibrasi pada suntikan dan tidak bias oleh pemilihan.** Namun semakan positif palsu (V1) kosong, dan kontras yang dikesan mungkin sebahagian besarnya topik artikel. Jalur ini **ditangguh** sebagai sampingan.

## 4. Kaveat dan pembetulan yang sudah direkod

- **P20 dan P21 membekukan seluruh prior pada semua center.** Prior center sasaran tidak diasingkan (Terra P20).
- **Clipping:** norma gradient selepas topeng < 5 pada trajectory yang dilapor. Namun norma penuh counterfactual dan sumbangan keadaan Adam belum diukur (Terra P21, contoh Lean).
- **Mekanisme "prior belajar sebelum emisi bermaklumat" konsisten dengan data, tetapi belum terbukti unik.** Pesaingnya: warm-up hanya membawa model ke basin optimisasi lain (Terra P21).
- **Kos warm-up dan π0:** perpecahan palsu center satu-sense naik (.13 → .20).
- **Diagnostik R4:** "0 sasaran lari" hanya benar bagi purata seed.
  - Mengikut seed 17/29/43, sasaran dengan lebihan > .20 ialah IB2s 2/1/0 dan IB2d0 1/2/1.
  - P22 melapor 3 pasangan sasaran-seed (jumlah merentas seed) bagi IB2s dan warm pada 50:50.
  - Korelasi terkumpul +.4 kemungkinan besar dikelirukan oleh komposisi strata, tetapi sumbangan strata belum diukur secara kausal (Terra P20, Terra sintesis).
- **D19:** arah `d` yang dikongsi ialah penjelasan kuat bagi jalur "anchor tulen", bersama penyebut kecil dan kalibrasi yang tidak padan (critic D19, Terra D19). Ia bukan bukti bahawa setiap calon ialah hingar.
- **D19b:** `alat_sah` tidak mengesahkan kadar positif palsu, kerana V1 0/0 dan 0/9 kawalan layak. V3 menunjukkan jurang terpilih lawan tidak terpilih yang kecil pada suntikan pure, tetapi bukan kebebasan daripada semua bias pemilihan.
- **P22:** "setara" bermaksud serasi dalam ±.03 bagi estimand ini; keuntungan kecil masih mungkin. Erratum pelaksanaan P22.5 dibekukan sebelum run. Ia menghentikan pembacaan `gate_*`, memin rujukan dan menjadikan identiti fail-closed.

## 5. Yang belum diketahui

- Kenapa IB dan B2 (guru R4) sama-sama sekitar .58 pada pseudoword 50:50. Mungkin had data, panjang konteks, sifat pseudoword atau penilai. Nilai .58 ialah prestasi diperhatikan pada benchmark ini, bukan siling teori.
- Apa yang membezakan IB daripada baseline pada R4. IB2s − B2 = .003 [−.014, +.020], dan M0 juga lulus (`transfer_not_specific`).
- Sama ada IB benar-benar menggunakan center anchor dalam teks. D19b hanya mengukur korelasi korpus.
- Panjang warm-up optimum, dan sama ada regularisasi prior lain lebih baik.
- Pemetaan ke THRML (R5) dan sebarang tier perkakasan.

## 6. Artifak utama

- **Run keputusan:**
  - P17 `ising-b-p17-decision`
  - P18 `7a3309af…`
  - D19 `a3adeb54…`
  - D19b `3912e4cd…`
  - P19 `50a268dd…`
  - P20 `38af4ef1…`
  - P21 `cbf8e4fe…`
  - P22 `32015e24…`
  - diag. R4 `39c3a27c…`
- **Critic:** `D19_CRITIC.md`, `P19_CRITIC.md`; Lean `theory/D19Critic.lean`, `theory/P19Critic.lean`.
- **Terra:** `TERRA_ISING_B_P17_REVIEW.md`, `TERRA_D19_REVIEW.md`, `TERRA_P19_REVIEW.md`, `TERRA_P20_REVIEW.md`, `TERRA_P21_P22_REVIEW.md`.
- **Kod:**
  - `run_ising_b_purity.py`, `run_ising_b_frozen.py`, `run_ising_b_softhard.py`, `run_ising_b_pi0.py`, `run_ising_b_warm.py`, `run_ising_b_r4warm.py`;
  - `word_energy/prior_schedule.py`;
  - `measure_anchor_contrast3.py`;
  - Modal: `modal_p17.py`, `modal_d19b.py`, `modal_p21.py`.

## 7. Pilihan arah seterusnya (keputusan pengguna)

**Cadangan Terra (`TERRA_SYNTHESIS_REVIEW.md` §4):** audit deskriptif R4 berasaskan artifak yang sudah dilog, dengan soalan dibekukan dahulu dan dilabel eksploratori.
- Ia membandingkan IB2s, B2, IB2d0 dan M0 secara berpasangan pada sasaran yang sama: AUC/null, CI, taburan per sasaran, support dan strata.
- Tujuannya membezakan "skor di atas null tetapi sumbangan Ising belum terasing" daripada dakwaan siling data atau penilai.
- Tiada split mentah dibaca dan tiada latihan.

Terra akan mengutamakan R5 jika matlamat terdekat ialah pemetaan simulator/hardware, atau D19b jika keputusan seterusnya bergantung pada sama ada anchor digunakan.

1. **Siasat skor .58 pada pseudoword:** audit deskriptif R4 seperti di atas dahulu, kemudian mungkin saiz data atau panjang konteks.
2. **R5 THRML:** terjemah IB2 R3/P21 ke THRML dengan fixture kecil yang tepat dahulu, mengikut kontrak tier.
3. **Sambung D19b:** baiki V1 dengan kawalan yang mempunyai kontras palsu yang boleh diulang, dan uji pada sasaran bebas.
4. **Perhalusi warm-up dalam sintetik:** panjang warm-up, atau regularisasi prior. Nilainya kurang untuk teks kerana P22 neutral.
