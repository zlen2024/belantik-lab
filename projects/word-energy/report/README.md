Status: DRAF — hasil akhir (G4) belum siap. HEAD: d03b12b. Dikemas kini: 2026-12-01

# Laporan teknikal Word Energy (IB2 → Z1): indeks

Folder ini mengandungi **rangka laporan hidup** bagi projek Word Energy, branch `sense-mechanism-gate`. Ia hanya melaporkan; ia tidak mengubah spec beku, verdict, kod atau data. Sumber kebenaran tetap `notes/ISING_B_RESULTS.md`, `notes/SENSE_MECHANISM_GATE_PROTOCOL.md`, git log dan MLflow tempatan.

## Kandungan

| Fail / folder | Isi | Status |
|---|---|---|
| [REPORT.md](REPORT.md) | Laporan utama, 11 bahagian | draf penuh; placeholder G4/P46 |
| [TIMELINE.md](TIMELINE.md) | Kronologi commit keputusan: tarikh, hash, Pindaan, verdict | draf; verdict disemak dengan skrip |
| [GLOSSARY.md](GLOSSARY.md) | Istilah dalam bahasa mudah | draf |
| [SOURCES.md](SOURCES.md) | Dakwaan → fail / commit / MLflow run id | draf; 8 baris TBD |
| [CHANGELOG.md](CHANGELOG.md) | Log setiap kemas kini laporan | aktif |
| `figures/` | Rajah daripada artifak JSON sedia ada sahaja | kosong |
| `scripts/` | Skrip kecil baca sahaja untuk jadual/rajah | `check_timeline_verdicts.py` |
| `drafts/` | Bahagian yang belum siap | kosong |

## Status bahagian REPORT.md

| § | Bahagian | Status |
|---|---|---|
| 1 | Ringkasan | draf |
| 2 | Motivasi | draf |
| 3 | Model IB2 | draf |
| 4 | Pemetaan ke Z1 | draf |
| 5 | Kaedah latihan hibrid | draf |
| 6 | Garis masa eksperimen | draf |
| 7 | Keputusan semantik | draf |
| 8 | Pengajaran metodologi | draf |
| 9 | Had dan apa yang bukan didakwa | draf |
| 10 | Kerja seterusnya | draf; §10.1 P46 dan §10.2 G4 ⏳ MENUNGGU |
| 11 | Kos | draf |

## Peraturan laporan

- Setiap angka mesti ada sumber (fail + commit). Jika tiada, tulis **TBD**.
- Tag dakwaan: **[Ukur]** (diukur dalam artifak), **[Lean]** (dibuktikan dalam Lean, bagi pernyataan yang dikodkan sahaja), **[Inferens]** (tafsiran).
- Tier dibezakan: classical reference / THRML simulator (laptop) / THRML simulator di Modal (CPU remote) / cip fizikal (**tiada setakat ini**).
- Tiada SemCor, holdout, PW-EVAL atau kunci `eval_*` dibuka untuk laporan ini. Tiada training, Modal, extro-sim atau hardware.
