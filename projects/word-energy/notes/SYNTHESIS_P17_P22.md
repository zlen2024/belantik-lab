# Sintesis jalur anchor → prior (Pindaan 17–22, D17a, D19, D19b)

Tarikh: 29 November 2026. Branch `sense-mechanism-gate`.

Nota ini meringkaskan dan tidak menggantikan rekod asal:
- [SENSE_MECHANISM_GATE_PROTOCOL.md](SENSE_MECHANISM_GATE_PROTOCOL.md) (spec beku);
- [ISING_B_RESULTS.md](ISING_B_RESULTS.md) (keputusan, pindaan critic, pembetulan);
- ulasan Terra dan critic yang dipautkan di bawah.

Semua kerja ialah **rujukan klasik** (float64, enumerasi tepat): CPU tempatan atau kontena CPU Modal (`remote_simulator`). Tiada THRML, Torx atau cip. SemCor dan holdout tidak disentuh.

## 1. Soalan asal dan jawapannya

**Soalan.** P16 menunjukkan IB2 dari kosong lulus R3 sintetik apabila setiap sense 50:50 disalin ke center tambahan. Critic mencadangkan mekanisme **anchor satu-sense**. Dua soalan menyusul:
- Adakah anchor perlu tulen?
- Adakah mekanisme ini menerangkan kejayaan IB pada R4 pseudoword?

**Jawapan ringkas [Inferens].**
- Kegagalan "anchor bercampur" dalam sintetik **sebahagian besarnya disebabkan oleh prior selector π yang lari**, bukan ketulenan anchor semata-mata.
- Prior lari boleh dibetulkan tanpa oracle melalui **warm-up prior**.
- Dalam teks pseudoword (pw3b), prior tidak lari, jadi warm-up neutral.
- Kejayaan R4 tidak diterangkan oleh mekanisme ini. Pengukuran anchor dalam teks pula (D19/D19b) belum memberi bukti kukuh.

## 2. Garis masa dan verdict beku

| Langkah | Soalan | Verdict beku | Angka utama [Ukur] |
|---|---|---|---|
| P17 | Anchor tulen lawan bercampur (sintetik) | `purity_needed` | IB2s pure .990, p75 .888, mixed .575; Δ +.414 (5/5) |
| D17a | Indeks anchor dalam pw3b | tidak bermaklumat | Null ceiling .73–.85; 16/45 sasaran boleh diukur |
| P18 | Selector center tambahan dibekukan (κ = π = 0) | `gap_persists_frozen` | fx pure .990, mixed .521; Δ +.468 |
| D19 | Kontras anchor dalam PW-TRAIN | deskriptif: "seperti anchor tulen" | R > 1 pada 27/45; ρ(R4) −.11 |
| D19b | Alat ukur dibaiki (tiga hala, Modal) | `alat_sah` (V1 kosong) | "Separa, setara p75" (R3 .42/.29/.52); dikesan dalam artikel 9/29; ρ(R4) +.17 |
| P19 | Kredit soft lawan hard (MSSG) | `hard_breaks_pure` | Hard pure .70; mixed tiada keuntungan |
| P20 | π = 0 pada semua center (oracle) | `prior_runaway_supported` | Mixed .575 → .856 (5/5); kos 90:10 −.13 hingga −.15 |
| Diag. R4 | Adakah prior R4 lari? (post hoc) | — | 50:50 ≈ .60; 90:10 kurang condong (.57 lawan .87) |
| P21 | Warm-up π (3000 update), generator baharu | `nonoracle_prior_works` | Mixed .567 → .841 (5/5); 98% manfaat oracle; kos 90:10 −.025 |
| P22 | Warm-up pada R4 pw3b | `warm_equivalent_r4` | Warm .579 lawan IB2s .583; Dw −.0035 [−.010, +.003] |

## 3. Apa yang kita tahu sekarang

1. **[Ukur] Dalam sintetik, IB2 dengan objective LOO asal membiarkan prior π lari pada center 50:50 bercampur.** Skew |σ(π) − .5| ialah .37–.38, menyebabkan selector runtuh ke satu komponen (penggunaan minoriti ≈ .09).
2. **[Ukur] Membekukan π memulihkan mixed.** Ia berlaku sama ada sepanjang latihan (P20, oracle) atau hanya separuh pertama (P21, tanpa oracle). Keputusan ini berulang pada lima generator baharu.
3. **[Inferens] Bacaan P17 dan P18 perlu disemak semula.** Verdict beku kekal sah, tetapi jurang pure − mixed (.41) mengecil kepada ≈ .13 apabila prior dikawal. Ketulenan anchor masih menyumbang, tetapi bukan punca utama.
4. **[Ukur] Kredit hard (MSSG) tidak membantu**, sama ada dengan prior bebas (P19) atau dikawal (P20: −.20 lawan LOO-π0).
5. **[Ukur] Dalam pw3b, prior IB tidak lari secara purata seed, dan warm-up tidak mengubah prestasi (P22).** IB2s, IB2s-warm dan B2 semuanya ≈ .58 pada 50:50.
6. **[Ukur] Alat ukur anchor tiga hala (D19b) terkalibrasi pada suntikan dan tidak bias oleh pemilihan.** Namun semakan positif palsu (V1) kosong, dan kontras yang dikesan mungkin sebahagian besarnya topik artikel. Jalur ini **ditangguh** sebagai sampingan.

## 4. Kaveat dan pembetulan yang sudah direkod

- **P20 dan P21 membekukan seluruh prior pada semua center.** Prior center sasaran tidak diasingkan (Terra P20).
- **Clipping:** norma gradient selepas topeng < 5 pada trajectory yang dilapor. Namun norma penuh counterfactual dan sumbangan keadaan Adam belum diukur (Terra P21, contoh Lean).
- **Mekanisme "prior belajar sebelum emisi bermaklumat" konsisten dengan data, tetapi belum terbukti unik.** Pesaingnya: warm-up hanya membawa model ke basin optimisasi lain (Terra P21).
- **Kos warm-up dan π0:** perpecahan palsu center satu-sense naik (.13 → .20).
- **Diagnostik R4:** "0 sasaran lari" hanya benar bagi purata seed. Mengikut seed, ada 1–3. Korelasi terkumpul +.4 ialah kesan strata (Terra P20).
- **D19:** jalur "anchor tulen" ialah artifak arah `d` yang dikongsi (critic D19, Terra D19).
- **P22:** "setara" bermaksud serasi dalam ±.03 bagi estimand ini; keuntungan kecil masih mungkin. Erratum pelaksanaan P22.5 dibekukan sebelum run. Ia menghentikan pembacaan `gate_*`, memin rujukan dan menjadikan identiti fail-closed.

## 5. Yang belum diketahui

- Kenapa IB, B2 dan guru semuanya tersekat sekitar .58 pada pseudoword 50:50: had data, panjang konteks, sifat pseudoword, atau penilai.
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

1. **Siasat siling .58 pada pseudoword:** bandingkan saiz data latihan atau panjang konteks pada R4, secara deskriptif dahulu.
2. **R5 THRML:** terjemah IB2 R3/P21 ke THRML dengan fixture kecil yang tepat dahulu, mengikut kontrak tier.
3. **Sambung D19b:** baiki V1 dengan kawalan yang mempunyai kontras palsu yang boleh diulang, dan uji pada sasaran bebas.
4. **Perhalusi warm-up dalam sintetik:** panjang warm-up, atau regularisasi prior. Nilainya kurang untuk teks kerana P22 neutral.
