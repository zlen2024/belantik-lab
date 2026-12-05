# Draf v2 Pindaan 50c: probe masa, kemudian pradaftar semula G4-0 (5 Disember 2026)

Status: **draf, belum dibekukan.** Tiada kod ditulis, tiada run. Menggantikan `PINDAAN_50C_PRADAFTAR_SEMULA_DRAF.md` selepas `OPUS_PINDAAN_50C_RERUN_CRITIC.md` (6/10; B1–B3, N1–N8).

## 0. Probe masa buta (berasingan; dijalankan sebelum pembekuan; perlu kelulusan sendiri)

- **Tujuan:** mengukur masa dibilkan setiap pusingan hibrid hangat, untuk memilih had H sahaja.
- **Kod:** fail baharu `scripts/modal_probe_g4_time.py` (app Modal sendiri; tiada fail yang di-hash diubah). Imej, `cpu=1.0`, `memory=2048`, `max_containers=12`, 4 job × 4 window, sampler `pt_cf_cached` M3 dan `cached_classical`: sama seperti `step_job`. `timeout=300`, `retries=0`.
- **Input:** seed 17, θ permulaan, window t = 0. **Kunci `[501, 4, 17, 0, posterior, a]`, a = 2…7** (G4-0 hanya menggunakan a ∈ {0, 1}).
- **Buta:** fungsi jauh membuang trace dan memulangkan `seconds` sahaja. Tiada oracle, Rule A atau trace dipulangkan, dicetak atau disimpan.
- **Susunan:** satu proses klien, 6 pusingan berturutan. Ukuran setiap pusingan = jumlah `seconds` 4 job. m = **median pusingan 2–6** (pusingan 1 ialah sejuk, dilaporkan berasingan).
- **Peraturan pilihan H (ditetapkan sekarang):**
  - m ≤ 65 s → H = 4.0;
  - 65 < m ≤ 82 s → H = 4.3;
  - m > 82 s, atau mana-mana pusingan gagal/tamat masa → tiada pembekuan; reka bentuk dikaji semula.
- **Kos [Inferens]:** ≈ USD 0.03 had atas jika 44–82 s; kes terburuk mutlak 6 × 0.0631 = USD 0.38. Berhenti pada kegagalan pertama.
- **Had probe:** satu sesi, satu hos mungkin; P48 menunjukkan beza antara sesi ≈ 15%. Satu seed, satu t. Ia tidak menjamin run 2 siap.

**Keputusan probe [Ukur, 5 Disember 2026; `.p50c_probe.json`]:** saat dibilkan setiap pusingan 79.4, 44.7, 42.5, 42.8, 42.9, 42.7; m = **42.8 s**; tiada kegagalan; kos had atas USD 0.0155. Peraturan memberi **H = 4.0**. `project_prior_usd` run 2 ≥ 5.07 + 0.0123 + 0.0155 = 5.098 → **5.10**. [Inferens] Hibrid dijangka ≈ 900 × 42.8 s × `RATE_UPPER` ≈ USD 2.0.

## 1. Run 1 dan penutupan

[Ukur] `manifest` (`93a1b2b4…`, commit `6525bea`), `dp`, `parity`, `smoke` (48/48), 207 trajektori klasik; hibrid satu (seed 17, t = 0), 82 s; `paused_cost` (unjuran 4.91; projek 9.98). Kos had atas run 1 = USD 0.0123. Hasil yang dilihat: satu `('update', 0)` bagi seed 17, t = 0; tiada p, τ̂, K, label, gate atau nilai klasik.

**Penutupan (sebelum sebarang fail yang di-hash atau teks 50a–50b diubah; perlu kelulusan pengguna):**
1. `.venv/Scripts/python -m scripts.run_g4_0a final --abandon-paused` → `g4_0_invalid`.
2. Tag MLflow run itu `close_reason=paused_cost_projection`, `superseded_by=Pindaan 50c`; log `hybrid.log`, `smoke.log` dan senarai SHA-256 setiap fail `.g4_0a/`. `hybrid_state.pkl` mengandungi bacaan bersegel; tidak dibuka.
3. `.g4_0a/` → `.g4_0a_run1/` (≈ 488 MB), baca sahaja, `.g4_0a*/` ditambah pada `.gitignore`. Sandaran luar peranti belum disahkan wujud; ia direkod sebagai belum dibuat sehingga dibuat.

`project_prior_usd` run 2 = 5.07 + 0.0123 + kos probe (+ 0.095 bagi setiap cubaan smoke tanpa rekod), dibundar ke atas; disemak dengan papan pemuka Modal oleh pengguna sebelum `manifest`.

## 2. Apa yang tidak berubah

Rule A, sijil DP, gate D/G/Lm, lengan bias, kanari 50b, tertib verdict, sampler M3, T = 300, tiga seed, kunci RNG G4-0 yang sama. Semua stage dijalankan semula; tiada hasil run 1 diguna semula. Perbandingan hash smoke run 2 dengan run 1 (hash sahaja) dilaporkan, bukan gate.

## 3. Pengawal kos dan gangguan (menggantikan 50a §7 pengawal kos hibrid dan nota 50a.1 "hantar semula hibrid")

S = `smoke_cost` + `RATE_UPPER` × (`billed_s` + `lost_s`). `STEP_TIMEOUT_S` = **300 s**. W = 4 × 300 × `RATE_UPPER` = USD 0.0631. R = **0.15**. P = `project_prior_usd`. Had: H (daripada §0) dan 9.50 (projek).

1. **Had keras sebelum setiap penghantaran pusingan** (attempt 0, attempt 1, hantar semula, pusingan pertama selepas resume): jika S + W + R > H atau P + S + W + R > 9.50, tulis penanda jeda dan berhenti.
2. **Unjuran sebelum setiap (seed, t), hanya apabila `step_s` ≥ 20 entri** (termasuk entri berganda dan sejuk selepas resume): S + min(`step_s`) × (seed, t) berbaki × 1.10 × `RATE_UPPER` + R, terhadap H dan 9.50. Sebelum 20 entri hanya had keras; unjuran smoke 50a §9 tidak dipakai.
3. **Jeda adalah muktamad bagi hibrid:** `final --abandon-paused` → `g4_0_invalid`. Tiada kenaikan had di tengah run. Peraturan jeda `control` 50b kekal.
4. **Gangguan:**
   - Exception yang dinaikkan oleh iterator `starmap` daripada jenis `modal.exception.ConnectionError`, `InternalFailure`, `OSError`, `grpclib.exceptions.StreamTerminatedError`, `grpclib.exceptions.GRPCError`, `asyncio.TimeoutError`, atau `AttributeError` yang mesejnya mengandungi `_transport`: infrastruktur. Semua job pusingan dicaj 300 s, dihantar semula dengan kunci sama selepas semakan 1.
   - Exception dalam senarai hasil: `FunctionTimeoutError`, `modal.exception.ConnectionError`, `InternalFailure`, `OSError`: infrastruktur. Selainnya ralat kod.
   - Exception lain: ralat kod → `code_error` → `g4_0_invalid`.
   - Selepas 5 hantar semula berturut-turut: state disimpan, proses keluar, boleh disambung.
   - `KeyboardInterrupt`, `CancelledError`, laptop mati: `inflight` dicaj semasa resume.
5. **Penanda jeda** `.g4_0a/hybrid_paused.json` (atomik): S, W, R, H, n, min, p90, unjuran, peraturan pencetus, `(seed, t, attempt)` seterusnya. Tiada medan hasil. `hybrid` enggan berjalan jika ia wujud; `final` menganggapnya jeda.

## 4. Risiko [Inferens]

- Peraturan min × 1.10 berhenti pada n = 20 hanya jika min > ≈ 76 s [Lean `mean_switch`, bagi H = 4.0]. Had keras membenarkan run siap tanpa kegagalan jika purata ≤ 79.7 s (H = 4.0) atau ≤ 86.1 s (H = 4.3) [Lean `recommended_numbers`].
- Min ialah penganggar optimistik: run mungkin lulus unjuran tetapi dihentikan had keras kemudian, selepas membelanjakan hampir H.
- Masa job `control` 50b (timeout 230 s) tidak diubah.

## 5. Perubahan kod (selepas pembekuan)

- `modal_g4_0a.py`: `STEP_TIMEOUT_S = 300`; had keras sebelum setiap penghantaran; pengelasan §3.4; penanda jeda.
- `g4_0_core.py`: `CONTROL_RESERVE = .15`; `COST_CAP = H`; `cost_projection` (min × 1.10, n ≥ 20).
- `run_g4_0a.py`: `spec_sha` meliputi dari `## Pindaan 50a:` hingga `\n## ` pertama selepas `## Pindaan 50c:`, gagal jika 50c tiada; `final` mengambil penanda jeda hibrid. Selepas `manifest`, tiada `###` ditambah di dalam 50a–50c.
- Ujian negatif: had keras sebelum attempt 0, attempt 1, hantar semula, resume; jeda muktamad; `StreamTerminatedError` dan `AttributeError('_transport')` dinaikkan → infra; `AttributeError` lain atau `ValueError` dipulangkan → `code_error`; pertukaran mod tepat pada entri ke-20; W = 0.0631.
- Komit sebelum `manifest`. Satu semakan kod Opus.

## 6. Tertib dan masa [Ukur run 1 melainkan ditanda]

probe → penutupan run 1 → pembekuan → kod + semakan → `manifest` → `dp` (≈ 15 min) → `parity` (36 min) → `smoke` → klasik (53 min) → hibrid (jangkaan USD 2.1–3.3 pada 44–70 s, ≈ 4–6 jam dinding [Inferens]) → `control` → `power` → `final`. Setiap stage perlu kelulusan pengguna. Laptop mesti berjaga, berkuasa AC dan pada rangkaian stabil semasa hibrid.

## 7. Had

Run 2 direka selepas melihat masa dan satu `update` daripada run 1; laporan mesti menyebut run 1 dan `g4_0_invalid`nya. Had lain: 50a §10.
