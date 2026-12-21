# Logbook MLflow: Word Energy

Status: Disemak Terra/Astra 2026-12-01, HEAD `d03b12b` ✎T. Branch `sense-mechanism-gate`; semakan DB semasa, bukan angka snapshot lama.

Sumber: `tracking/mlflow.db`, dibaca dalam mod read-only dengan `sqlite3`. Tiada run diubah.

Kandungan: **1,212 run**, 36 experiment bernombor 1–36 yang mempunyai run; terdapat juga experiment `Default` ID 0 yang kosong (jumlah 37 experiment dalam DB). ✎T [Ukur]

Cara membaca:
- **"Verdict"** tanpa ✎T diambil daripada tag `verdict`; keputusan yang ditambah ✎T diperoleh daripada nota/rekod sejarah, **bukan** dakwaan tag telah wujud. Verdict gate bukan verdict untuk setiap run seed. [Ukur] ✎T
- Lajur "Tujuan" dan "Apa kita buat" ditulis berdasarkan nama run dan nota projek. Ini ringkasan [Inferens].
- Untuk angka dan spec penuh, rujuk `notes/ISING_B_RESULTS.md` dan `notes/SENSE_MECHANISM_GATE_PROTOCOL.md`.
- Untuk melihat run sendiri:
  ```powershell
  $env:MLFLOW_TRACKING_URI = "sqlite:///$((Resolve-Path tracking/mlflow.db).Path.Replace('\','/'))"
  .venv/Scripts/mlflow.exe ui
  ```

---

## Gambaran besar (5 fasa)

| Fasa | Tarikh | Experiment | Soalan besar |
|---|---|---|---|
| **A. Infrastruktur dan rujukan** | 12–15 Nov | 1–7 | Adakah persamaan, tanda dan sampler kita betul pada contoh kecil? Model Gaussian berbanding Ising? |
| **B. Data sintetik** | 16–17 Nov | 8–11 | Adakah model boleh mempelajari struktur yang ditanam sendiri? |
| **C. Data sebenar (termasuk text8, WikiText-2 dan sumber lain)** ✎T | 17–22 Nov | 12–35 | Perbandingan lexical/ranking, konteks, kapasiti spin dan liputan; tidak semuanya ujian semantic sense langsung. ✎T |
| **D. Mekanisme maksud (IB2)** | 22–29 Nov | 36 (stage1 → P22) | Adakah selector h benar-benar memilih *maksud* perkataan? |
| **E. Laluan ke cip Z1 + latihan hibrid** | 29 Nov – 1 Dis | 36 (R5 → P44) | Pemetaan combinatorial dan sampling/training simulator ke arah Z1; keserasian backend fizikal belum disahkan. ✎T |

---

## Fasa A: Infrastruktur dan rujukan (12–15 Nov)

| Exp | Nama | Run | Tarikh | Tujuan | Apa kita buat |
|---|---|---|---|---|---|
| 1 | infrastructure-smoke | 1 | 12 Nov | Semak MLflow tempatan berfungsi | Satu run sintetik. Ini bukan eksperimen sebenar. |
| 2 | reference-foundation | 6 (1 FAILED) | 12–15 Nov | Rujukan klasik tepat; THRML lawan tepat pada 6 spin | Gaussian + Ising, pariti simulator dan audit 4 chain seed 17/29/43 ✎T |
| 3 | exact-training | 81 | 12–15 Nov | Latih Ising kecil secara tepat (enumerasi) dan kedudukan perkataan | Precheck/ranking, collapse, attribution/transplant, corrected F3 dan spectral-init; bukan sekadar ranking ✎T |
| 4 | gaussian-lexical | 4 | 12 Nov | Baseline Gaussian untuk leksikon | Precheck, 3 seed |
| 5 | gaussian-joint-quadrature | 48 | 13–15 Nov | Kira tenaga bersama Gaussian dengan kuadratur | Precheck, audit validation dan test-region historis serta classical sampler; nama metadata sahaja disemak, data test tidak dibuka ✎T |
| 6 | gaussian-capacity-ablation | 8 | 13 Nov | Berapa komponen campuran Gaussian (m1, m4) diperlukan | Ablation kapasiti |
| 7 | contextual-vector | 15 | 13 Nov | Baseline vektor kontekstual (tied/untied, d3/d6) | Pengesahan 3 seed |

---

## Fasa B: Data sintetik (16–17 Nov)

| Exp | Nama | Run | Tarikh | Tujuan | Apa kita buat |
|---|---|---|---|---|---|
| 8 | fresh-synthetic-v2 | 73 | 16 Nov | Corpus sintetik baru; init rawak lawan spectral lawan permuted | Banyak seed model |
| 9 | corpus227-permutation-panel-v1 | 33 | 16 Nov | Uji sensitiviti susunan pada satu corpus sintetik 227 yang dipilih selepas keputusan dilihat ✎T | 8 permutasi × 4 seed + ringkasan; bukan 32 corpus bebas ✎T |
| 10 | entropy-intervention-v1 | 50 (1 KILLED) | 16–17 Nov | Intervensi entropi pada anchor bank atau song dalam corpus 227 ✎T | baseline, early-bank, late-bank, early-song × 3 susunan × 4 seed; 48 run + 1 KILLED + ringkasan ✎T |
| 11 | capacity-feasibility-audit | 1 | 17 Nov | Adakah kapasiti model cukup? | Kawalan witness |

---

## Fasa C: Data sebenar (17–22 Nov)

| Exp | Nama | Run | Tarikh | Tujuan | Apa kita buat |
|---|---|---|---|---|---|
| 12 | text8-lexical-development | 17 | 17 Nov | Ising lawan vector-ranking dan SGNS pada lexical noise discrimination; bukan accuracy sense ✎T | Data dibekukan, 4 arm × 3 seed, ringkasan dan audit tie/frequency/evaluator ✎T |
| 13 | text8-frequency-role-factorial | 14 | 17 Nov | Kesan frekuensi berbanding "role" | Faktorial tied/role × frekuensi |
| 14 | text8-frequency-shuffle-control | 7 | 18 Nov | Kawalan: shuffle frekuensi | 3 seed |
| 15 | text8-fresh-multi-shuffle | 26 | 18 Nov | Ulang dengan banyak shuffle baru | Multi-shuffle |
| 16 | wikitext2-doc-development | 20 | 18 Nov | Pindah ke WikiText-2 (tahap dokumen) | Asal lawan shuffle |
| 17 | wikitext2-matched-vectors | 7 | 18 Nov | Vektor dengan kapasiti sepadan (shared/directed) | 3 seed |
| 18 | thrml-learned-pair-parity | 2 | 18 Nov | Dua pasangan bank–river/money yang dipelajari: THRML simulator lawan enumerasi ✎T | 4 chain × 3 seed sampler; asal gagal MCSE, susulan precision lulus; bukan chip ✎T |
| 19 | wic-context-probe | 2 | 18 Nov | Siasatan konteks pada dev WiC | Satu probe + pembetulan numerik |
| 20 | wikitext2-joint-context | 15 | 19 Nov | Konteks bersama (joint) lawan tambahan pasangan lawan vektor | 3 seed + shuffle |
| 21 | wikitext2-four-spin-context | 14 | 19 Nov | Konteks dengan 4 spin | joint4 / pair_add4 / vector10 |
| 22 | thrml-four-spin-parity | 2 | 19–21 Nov ✎T | THRML lawan tepat pada model 4 spin yang dipelajari | Pariti + R post hoc |
| 23 | wikitext2-four-spin-readout | 2 | 20 Nov | Checkpoint sama, bacaan joint lawan additive | 2 run |
| 24 | full-vocabulary-retrieval | 3 | 20 Nov | Retrieval 2,000 calon | + pembetulan + replikasi EWT |
| 25 | fixed-compute-window-scale | 7 (2 FAILED) | 20 Nov | Skala ke 400k window, compute tetap | joint4 lawan vector10 |
| 26 | window-scale-shared-fork | 7 | 20 Nov | Versi berpasangan bagi exp 25 | 3 seed |
| 27 | full-softmax-pilot | 5 | 21 Nov | Loss full softmax, bukan negative sampling | 3 seed + audit provenance |
| 28 | full-softmax-prior-ablation | 5 | 21 Nov | Prior log-count | 3 seed + AUC |
| 29 | full-softmax-matched-vector | 6 | 21 Nov | Vektor sepadan di bawah full softmax | + strata frekuensi |
| 30 | two-cue-fixtures | 5 | 21 Nov | Fixture dua cue (dua minima, anchor) | Pariti tangan + audit data |
| 31 | natural-context-evaluation | 26 | 21–22 Nov | Liputan dan penilaian development merentas sumber, termasuk SWORDS dan sumber lain ✎T | Coverage, overlap, primitive, pilots serta tiga run metadata SemCor train/grouped-dev/document controls; bukan semuanya label-blind ✎T |
| 32 | spin-capacity-lexical | 12 | 22 Nov | Ising4/6 lawan vector10/21 | 3 seed |
| 33 | spin-coupling-control | 12 | 22 Nov | Gandingan tetap lawan diagih semula | 3 seed |
| 34 | spin8-prospective | 9 | 22 Nov | Ujian prospektif 8 spin | ising6 lawan ising8 |
| 35 | learnable-w-strength | 7 | 22 Nov | W tetap lawan W dipelajari | 2 arm × 3 seed dan 1 run metadata crossover inner-dev ✎T |

---

## Fasa D: Mekanisme maksud, IB2 (exp 36, 22–29 Nov)

Experiment 36 `word-energy-sense-mechanism-gate` mengandungi **660 run**. Kumpulan di bawah mengikut Pindaan (pindaan spec).

### D1. Stage 1–2 dan pseudoword (22 Nov)

| Kumpulan | Run | Tujuan | Verdict / nota |
|---|---|---|---|
| stage1 (H/A/B/C/D) + oracle witness | 18 ✎T | Polysemy sintetik, 15 run latihan + witness + summary + critic ✎T | v1 0/15 dan tidak sah reka bentuk; stage1 v2x6k stop C 0/3 D 1/3 ✎T (sumber: `notes/SENSE_GATE_STAGE1_RESULTS.md`, `eb6eb8f`) |
| stage1v2, v2x6k, v2p | 44 ✎T | 36 run latihan, tiga summary, dua witness/critic dan tiga decision/test record ✎T | v2/x6k belum lulus; ujian P v2p validation 6/6, synthetic test 6/6 ✎T (sumber: `notes/SENSE_GATE_STAGE1_RESULTS.md`, `054be40`, `261335b`) |
| stage2 (C/D/V0/V1, Du/V1u, Duf/V1uf) | 24 run bertag `stage2`; summary/critic/data di luar 24 ✎T | Window WikiText FIT: tied/untied/frequency; 6 run Duf/V1uf termasuk P8 di bawah, jangan kira dua kali ✎T | C/D 0/3; Du susulan `ambiguous` ✎T (sumber: `notes/SENSE_MECHANISM_GATE_PROTOCOL.md`, `2d292e9`, `6ea5f62`) |
| r4a / pseudoword v2b–v3b | 7 | Instrumen AUC pseudoword sebagai kawalan positif | critic v3: "positive-control weakness" |
| pw3b + Pindaan 8 (duf) | 12: data + 6 train + 2 audit + decision + 2 critic ✎T | Audit frequency hijack + AUC pseudoword; termasuk 6 Duf/V1uf bertag stage2 yang sudah disebut di atas, di luar angka 12 ✎T | `hijack_cause_and_sense_signal` mekanikal; signal lemah, minority skew dan superiority vs Du gagal ✎T (sumber: `notes/DUF_RESULTS.md`, `da3268e`) |

### D2. Model sense-B dan Ising-B (22–23 Nov)

| Pindaan | Run | Tujuan | Verdict |
|---|---|---|---|
| P9 (sense-b R3/R4) | 20 bertag P9 + 1 data sintetik tanpa stage ✎T | Baseline B2/B1/B1w pada data sintetik R3 dan pseudoword R4 | R3 lulus 3/3; R4 `b_separates_senses` ✎T (sumber: `notes/SENSE_B_RESULTS.md`, `ed08967`, `eb8e227`) |
| P10 (ising-b R3) | 10 bertag P10-R3 + 1 critic ✎T | **IB2 pertama**, lawan IB1 dan B1m; 3 run bertag P10-R4 kemudian ialah baseline P15, bukan hasil R4 awal P10 ✎T | R3 `ib_cannot_recover_known_senses`; R4/R5 asal tidak dijalankan ✎T (sumber: `notes/ISING_B_RESULTS.md`, `84d4c92`) |
| (astra audit) | 1 | Audit emisi oracle | — |

### D3. Siri IB2 pada data sintetik (28 Nov)

| Pindaan | Run | Tujuan | Verdict |
|---|---|---|---|
| P11 | 7 | Pengoptimum IB2ws/IB2wsk | `ib_opt_not_sufficient` |
| P12 | 7 | Adakah code yang di-distill daripada guru klasik memulihkan pemisahan? (IB2d, IB2d0) ✎T | `ib_codes_recover_senses`; bukan bukti code dipelajari sendiri ✎T |
| P13 | 17 | Lengkung latihan U100–U1600 | `ib_adds_beyond_teacher` (verdict beku); critic menilai kesan sebagai artifak guru hampir peluang ✎T |
| P14 | 14 | Ujian putaran (rot45–75) | `ib_tracks_teacher` |
| P15 (R4) | 14 | Pindah ke pseudoword R4 | `transfer_not_specific` |

### D4. Hipotesis "topik dikongsi" dan prior (28–29 Nov)

| Pindaan | Run | Tujuan | Verdict |
|---|---|---|---|
| P16 | 62 bertag P16 + 1 critic ✎T | H_shared: IB2 lawan B2, topik bebas lawan dikongsi; ekuivalens Modal | `h_shared_supported`; prosa/control 90:10 mempunyai erratum ✎T |
| P17 | ~92 | Ketulenan data: pure / p75 / mixed | `purity_needed` |
| P18 | 46 | IB2 beku (fx) | `gap_persists_frozen` |
| d17a, d19, d19b | ~7 | Kalibrasi anchor + kontras | diagnostik |
| P19 | 61 | Posterior soft lawan hard | `hard_breaks_pure` |
| P20 | 61 | LOO lawan hard0 | `prior_runaway_supported` |
| P21 | 91 | Prior bukan-oracle (loo / pi0 / warm) | `nonoracle_prior_works` |
| P22 | 4 | Warm-up gradient prior π pada R4, bukan warm-start checkpoint ✎T | `warm_equivalent_r4` |
| d23 | 1 | Audit R4 | — |

---

## Fasa E: Laluan ke cip Z1 dan latihan hibrid (29 Nov – 1 Dis)

**Baris berikut menunjukkan run ringkasan terpilih; bukan setiap Pindaan mempunyai tepat satu run** (P38 dua, P45 tiada, dan S1 mempunyai fixture/critic tambahan). ✎T [Ukur]

| Masa | Pindaan | Run | Soalan dalam bahasa mudah | Verdict |
|---|---|---|---|---|
| 29/11 21:16 | P23 R5 | r5-thrml-fixture | Bolehkah THRML sampel IB2 dengan betul? | `sampler_not_converged` |
| 22:24 | P24 R5b | r5b-pt-decision | Adakah parallel tempering (PT) membetulkannya? | `pt_matches_exact` |
| 23:00 | P25 R5c | r5c-pt-decision | Pada window realistik? | `pt_not_converged_realistic` |
| 30/11 00:00 | P26 R5d | r5d-decision | Konfigurasi PT yang dibaiki | `pt_mostly_equivalent` |
| 00:49 | P27 R5e | r5e-decision | Adakah pengukuran terkalibrasi? | `measurement_not_calibrated` |
| 01:12 | P28 R5f | r5f-decision | Adakah ada bias pada kelas minoriti? | `no_minority_bias_detected` |
| 02:29 | P29 R5g | r5g-decision | Adakah selang R5d boleh dipercayai? | `r5d_intervals_reliable_on_subset` |
| 03:00 | P30 S1 | s1-decision | **Ujian semantik:** IB2 lawan B2 | `ib_b2_inconclusive`; beza sekitar −.015, CI sensitif bilangan resample ✎T |
| 03:18 | P31 S1b | s1b-b2d6 | B2 kecil (d6) lawan IB2 | `h_cap_rejected`, bacaan eksploratori; tag `reading`, bukan `verdict` ✎T (sumber: `notes/ISING_B_RESULTS.md`, `1423334`) |
| 03:16 | P32 Z1G | z1g-gadget | Pemetaan gadget k≤2 pada offset Z1 secara combinatorial; keupayaan backend belum disahkan ✎T | `gadget_exact_mixing_limited` |
| 03:42 | P33 Z1G-PT | z1gpt | PT atas graf gadget | `gadget_pt_partial` |
| 04:16 | P34 Z1G-W | z1gw-wstar | Window sukar W\* | `wrep_h_slow` |
| 05:01 | P35 **G1** | g1-fixture | Adakah matematik gradien betul? | ✅ `g1_pass` |
| 08:44 | P36 **G2** | g2-parity | Modal = laptop? | ✅ `g2_pass` |
| 08:54 | P37 **G3** | g3-gradient | Adakah gradien sampling betul? | ✅ `g3_pass` |
| 12:24 / 16:12 | P38 | p38-classical / p38-hybrid | Pilot WikiText-2; arm hibrid dihentikan sebelum latihan selepas gate exact gagal ✎T | ❌ `p38_invalid` (tag pada p38-hybrid sahaja) ✎T |
| 16:34 | P39 P38b | p38b-optimizer-audit | Kenapa P38 gagal? (Adam × batch) | `p38b_explained` |
| 17:01 | P40 | p40-fidelity | Latihan hibrid, Adam diteruskan | ⚠️ `p40_mixing_fail` |
| 17:24 | P41 | p41-stationary-init | Masalah permulaan atau kernel? | `p41_kernel_or_se` |
| 22:03 | P42 | p42-invariance | Adakah observable terpilih kekal pada satu segmen? Bukan bukti keseluruhan joint law ✎T | ✅ `p42_invariant` |
| 22:42 | P43 | p43-cluster-flip | Tambah langkah flip kluster (CF) | ✅ `p43_calibrated` |
| 01/12 09:31 | P44 | p44-fidelity | 8 langkah latihan hibrid simulator dengan PT + CF di host; bukan chip ✎T | ✅ **`p44_pass`** pada gate dan sampel diuji ✎T |
| 09:55 | P45 | (tiada run MLflow) | Errata + kod keputusan fail-closed | verdict lama tidak berubah |
| selepas P45 | P46 | (tiada run MLflow pada snapshot semakan) ✎T | Kajian tempoh PT+CF: kod dan log lokal wujud; status eksperimen tidak disimpulkan daripada ketiadaan run DB ✎T | Belum ada verdict dalam DB pada semakan ✎T |

Larian critic dan diagnostik dalam fasa ini: `r5-critic-diagnostics`, `r5c-critic-posthoc-diagnostics`, `s1-critic-diagnostics`, `p19-critic-diagnostics`, `r4-prior-skew-posthoc`.

---

## Statistik ringkas [Ukur]

- **Status run:** 1,208 FINISHED, 3 FAILED (exp 2, 25), 1 KILLED (exp 10); semua lifecycle `active`. ✎T
- **Run bertag `verdict`: 34**, termasuk `pseudoword-v3-critic`; rujuk senarai dan query di bawah. ✎T
- **Tier:** tag `execution_tier`: 1,172 `classical`, 27 `thrml_simulator`, 13 tanpa tag; tag `device_class`: 951 `cpu_gpu_simulator`, 251 `remote_simulator`, 10 tanpa tag. Kedua-dua kategori bukan saling setara. Rekod kajian yang disemak belum membuktikan run cip; 10/13 tag yang tiada tidak boleh ditafsir sebagai bukti negatif. ✎T

## Jurang dalam rekod (untuk dibaiki)

- Run awal exp 36 (stage1/2, P8–P10, S1b) **tiada tag `verdict`**; keputusan boleh berada dalam nota, artifact keputusan atau tag lain seperti `reading`. ✎T
- P45 tiada run MLflow.
- Artifak MLflow dirujuk melalui URI setiap run; sebahagiannya dalam `mlruns/` yang diabaikan Git. Keadaan backup luar belum disahkan; simpan DB dan semua direktori artifact yang dirujuk bersama. ✎T

---

## Semakan Terra/Astra

[Ukur] ✎T Semakan Terra/Astra pada 1 Disember 2026, sekitar 11:04 MYT (UTC+08:00), branch `sense-mechanism-gate`, HEAD `d03b12b`; angka DB ialah snapshot semakan, boleh bertambah jika run baharu direkod. Astra GPT-6.2 High menyemak secara bebas padanan stage1/stage2, P8–P10 dan S1b kepada keputusan serta commit; Terra menyemak semula terhadap nota, SQL dan susunan run, mengaudit fasa A–E, dan bertanggungjawab atas suntingan. Tiada dataset larangan atau artifact dataset dibuka, tiada run diubah.

### 1. Ketepatan berbanding DB

[Ukur] ✎T `tracking/mlflow.db` mengandungi 1,212 run: 1,208 FINISHED, 3 FAILED dan 1 KILLED, semuanya lifecycle `active`. Ada 37 baris experiment, iaitu `Default` ID 0 kosong dan 36 experiment berisi (ID 1–36). Exp 1–35 menyumbang 552 run; exp 36 menyumbang 660. Baris A–C telah diperiksa satu persatu terhadap COUNT dan julat `start_time` dalam timezone MYT; julat itu merujuk waktu mula, bukan semestinya tarikh selesai.

[Ukur] ✎T Snapshot mempunyai **34** baris/34 run dengan tag literal `verdict`. Yang asalnya tertinggal daripada jumlah 33 ialah `pseudoword-v3-critic`, tag berupa ayat tentang positive-control weakness. Dalam senarai P23–P44, nama dan nilai tag yang dipaparkan sepadan dengan DB kecuali S1b yang memang memakai `reading`, dan P38 yang tag verdict-nya pada `p38-hybrid` sahaja. Run yang berkongsi nama tidak semestinya run sama; identiti utama ialah `run_uuid`.

[Ukur] ✎T Query berikut digunakan melalui Python `sqlite3`, dengan hanya metadata experiment/run dan tag `mlflow.runName`, `stage`, `verdict`, `execution_tier`, `device_class`; tanpa membaca kunci `eval_*`, artifact atau array terlarang:

```python
import sqlite3
from pathlib import Path
db = Path('tracking/mlflow.db').resolve()
c = sqlite3.connect(db.as_uri() + '?mode=ro', uri=True)

# Inventori termasuk Default kosong; masa DB ialah epoch milisaat UTC.
c.execute("""SELECT e.experiment_id,e.name,e.lifecycle_stage,COUNT(r.run_uuid),
  SUM(CASE WHEN r.status='FINISHED' THEN 1 ELSE 0 END),
  SUM(CASE WHEN r.status='FAILED' THEN 1 ELSE 0 END),
  SUM(CASE WHEN r.status='KILLED' THEN 1 ELSE 0 END),
  datetime(MIN(r.start_time)/1000,'unixepoch','+8 hours'),
  datetime(MAX(r.start_time)/1000,'unixepoch','+8 hours')
  FROM experiments e LEFT JOIN runs r ON r.experiment_id=e.experiment_id
  GROUP BY e.experiment_id ORDER BY e.experiment_id""")
c.execute('SELECT status,lifecycle_stage,COUNT(*) FROM runs GROUP BY 1,2')
c.execute("SELECT COUNT(*),COUNT(DISTINCT run_uuid) FROM tags WHERE key='verdict'")
c.execute("""SELECT COALESCE(n.value,r.name),v.value,
  datetime(r.start_time/1000,'unixepoch','+8 hours')
  FROM runs r JOIN tags v ON v.run_uuid=r.run_uuid AND v.key='verdict'
  LEFT JOIN tags n ON n.run_uuid=r.run_uuid AND n.key='mlflow.runName'
  ORDER BY r.start_time""")
c.execute("""SELECT COALESCE(t.value,'(no stage)'),COUNT(*) FROM runs r
  LEFT JOIN tags t ON t.run_uuid=r.run_uuid AND t.key='stage'
  WHERE r.experiment_id=36 GROUP BY 1 ORDER BY 1""")
c.execute("""SELECT key,value,COUNT(*) FROM tags
  WHERE key IN ('execution_tier','device_class') GROUP BY key,value""")
```

[Ukur] ✎T Untuk semak nama, status dan tag stage/verdict setiap run exp 36, query yang dipakai ialah `SELECT r.run_uuid, datetime(r.start_time/1000,'unixepoch','+8 hours'), r.status, COALESCE(n.value,r.name), COALESCE(s.value,''), COALESCE(v.value,'') FROM runs r LEFT JOIN tags n ON n.run_uuid=r.run_uuid AND n.key='mlflow.runName' LEFT JOIN tags s ON s.run_uuid=r.run_uuid AND s.key='stage' LEFT JOIN tags v ON v.run_uuid=r.run_uuid AND v.key='verdict' WHERE r.experiment_id=36 ORDER BY r.start_time`. Tiada `SELECT *` atas artifact atau data.

### 2. Tafsiran yang dibetulkan

[Inferens] ✎T Exp 3 merangkumi diagnosis collapse dan attribution, bukan hanya ranking. Exp 5 merangkumi precheck serta pelbagai audit validation/test-region historis dan sampler, bukan hanya audit validation; nama run sahaja tidak membuktikan kandungan atau kualiti setiap audit.

[Inferens] ✎T Exp 9 ialah sensitiviti susunan satu corpus 227 yang dipilih, bukan ujian 32 corpus bebas; exp 10 mempunyai empat arm spesifik, bukan semua kombinasi early/late dengan bank dan song. Sumber: `notes/ISING_CORPUS227_PERMUTATION_PANEL_RESULTS.md` dan nama run dalam DB.

[Inferens] ✎T Exp 12 mengukur lexical noise discrimination/ranking, bukan pemahaman sense; data dan tiga seed berkongsi sumber. Exp 18 ialah parity simulator untuk dua pasangan bank, susulan selepas precision asal gagal. Exp 31 mengandungi coverage, overlap, pilots dan run metadata sumber lain, jadi label umum `label-blind` bagi semua 26 run tidak disokong. Exp 35 ada 6 run fixed/learned dan satu crossover tambahan. Maklumat ini diperoleh daripada metadata/nama dan nota, bukan membaca dataset.

### 3. Run tertinggal / salah kumpul

[Ukur] ✎T Jadual berikut ialah **partition tepat berdasarkan tag `stage`**, bukan kiraan kajian saintifik yang saling terpisah. Ia merangkumi semua 660 run exp 36 sekali sahaja; ini menjelaskan summary/critic/data yang tidak kelihatan dalam baris ringkas D/E. Run tanpa stage disenaraikan berasingan.

| Kumpulan tahap DB | Run | Butiran tag |
|---|---:|---|
| Stage 1 | 52 | `1` 15; `stage1v2` 15; `stage1v2x6k` 15; `stage1v2p` 6; `stage1v2p-test` 1 |
| Stage 2 | 26 | `stage2` 24 termasuk enam Duf/V1uf P8; `stage2-critic` 1; `stage2-du-critic` 1 |
| pseudoword/P8 | 16 | `r4a` 6; `pw3b` 6; `pindaan8` 2; `pindaan8-critic` 2 |
| P9 | 20 | `pindaan9-r3` 10; `pindaan9-r4` 10 |
| P10 R3 | 11 | `pindaan10-r3` 10; critic 1 |
| P15 termasuk baseline | 14 | `pindaan15-r4` 10; critic 1; **3 baseline IB2 bertag `pindaan10-r4`** |
| P11–P14 | 47 | P11 7+critic 1; P12 7+critic 1; P13 16+critic 1; P14 13+critic 1 |
| P16–P22 | 419 | P16 62+critic 1; P17 92; P18 46; P19 61+critic 1; P20 61; P21 91; P22 4 |
| D17a/D19/D19b/D23 | 8 | 2/3/2/1 |
| P23–P44 dan posthoc | 28 | P23 1+critic 1; P24–29 masing-masing 1; P30 3; P31–37 masing-masing 1; P38 2; P39–44 masing-masing 1; `r5c_critic` 1; `posthoc` 1 |
| Tiada tag stage | 19 | Lihat senarai seterusnya; data, summary dan decision record bercampur |
| **Jumlah** | **660** | Tiada pertindihan dalam partition tag ini |

[Ukur] ✎T Kesemua 19 tanpa stage ialah `posthoc-mechanism-diagnostic-learnable-w`, `stage1-oracle-witness-planted-polysemy-v1`, `stage1-summary`, `stage1-v1-critic-record`, `stage1v2-preference-oracle-witness`, `stage1v2-summary`, `stage1v2-critic-record`, `stage1v2x6k-summary`, `stage1-final-decision-record`, `stage1v2p-summary`, `stage1v2p-decision-record`, `stage2-fit-windows`, `stage2-gate-summary`, `stage2-untied-gate-summary`, `pseudoword-fixture-data`, `pw3b-train-windows`, `duf-decision`, `sense-b-r3-synthetic-data` dan `astra-ib-r3-oracle-emission-audit`. Ia tidak semuanya diwakili secara individu dalam jadual ringkas asal; partition ini merekod kewujudannya tanpa menyifatkan setiap satu sebagai latihan.

[Ukur] ✎T Nama `r4-prior-skew-posthoc` dan run critic R5/R5c telah dikira dalam kumpulan stage/posthoc di atas. S1 mempunyai `s1-v4-fixture`, `s1-decision`, `s1-critic-diagnostics`; S1b satu run. P45 ialah rekod kod/erratum commit `32478bd`, bukan run MLflow. P46 telah dipradaftar `fa4d744` dan kod `d03b12b`, tetapi tiada run P46 dalam DB pada snapshot ini; ketiadaan itu tidak membuktikan tiada proses lokal berjalan.

### 4. Verdict yang diisi

[Ukur] ✎T Astra memadankan keputusan berikut; Terra mengesahkannya dalam nota/commit. Keputusan ialah untuk **ringkasan/gate**, bukan tag yang dipasang semula dalam DB dan bukan verdict kepada semua seed:

| Run keputusan | Keputusan daripada sumber | Sumber sejarah |
|---|---|---|
| `stage1-final-decision-record` `ff05523f…` | Stage 1 v2x6k tidak lulus; C 0/3, D 1/3 | `notes/SENSE_GATE_STAGE1_RESULTS.md`, `eb6eb8f` |
| `stage1v2p-decision-record` `9bb04aaf…` dan `stage1v2p-synthetic-test-once` `4d2ee941…` | Ujian P lulus validation 6/6 dan synthetic test 6/6 | `notes/SENSE_GATE_STAGE1_RESULTS.md`, `054be40`, `261335b` |
| `stage2-gate-summary` `2355fddc…` | C dan D masing-masing 0/3 | `notes/SENSE_MECHANISM_GATE_PROTOCOL.md`, `2d292e9` |
| `stage2-untied-gate-summary` `cd0730d5…` | Du `ambiguous` | `notes/SENSE_MECHANISM_GATE_PROTOCOL.md`, `6ea5f62` |
| `duf-decision` `29a302b6…` | `hijack_cause_and_sense_signal` mekanikal; signal lemah dan beberapa ramalan gagal | `notes/DUF_RESULTS.md`, `da3268e` |
| `sense-b-r3-gate` `0774e369…` / `sense-b-r4-pseudoword` `85338be6…` | R3 lulus; R4 `b_separates_senses` | `notes/SENSE_B_RESULTS.md`, `ed08967`, `eb8e227` |
| `ising-b-r3-gate` `c40657b8…` | `ib_cannot_recover_known_senses` | `notes/ISING_B_RESULTS.md`, `84d4c92` |
| `s1b-b2d6` `943e5e88…` | `h_cap_rejected`, bacaan eksploratori | `notes/ISING_B_RESULTS.md`, `1423334`; tag DB `reading`, bukan `verdict` |

### 5. Dakwaan berlebihan

[Inferens] ✎T `FINISHED` melaporkan status proses, bukan gate saintifik lulus. `classical` ialah tier, manakala `cpu_gpu_simulator`/`remote_simulator` ialah kelas device; menggabungkan kedua-duanya sebagai kategori yang sama mengelirukan. P44 menguji THRML simulator + host cluster flip pada 8 update, bukan Z1 fizikal, training panjang atau peningkatan semantik. P42 menguji observable terpilih, bukan bukti keseluruhan joint law. S1 ialah `inconclusive`; P13 verdict beku dikekalkan tetapi tafsiran critic membatasi dakwaan menambah maklumat di atas guru. Rujukan: `notes/TERRA_P42_P44_REVIEW.md`, `notes/TERRA_S1_REVIEW.md`, `notes/ISING_B_P13_CRITIC.md`.

[Inferens] ✎T Tiada pengesahan backup luar diperoleh daripada DB atau nota yang disemak. Ketiadaan tag hardware pada sebahagian run tidak membuktikan semua penggunaan hardware di luar tracker tidak wujud; kesimpulan projek yang disokong oleh rekod semasa ialah belum ada run cip fizikal yang telah disahkan.

### 6. Jadual perubahan

| Bahagian | Sebelum | Selepas | Sumber |
|---|---|---|---|
| Status dan inventori | ~1,520 run, 36 experiment | 1,212 run; 36 berisi + Default kosong; HEAD semakan | SQL `experiments`/`runs` |
| Fasa A–C | Ringkasan nama yang menghilangkan skop atau control | Exp 2/3/5/9/10/12/18/31/35 diperjelas; tarikh MYT exp 22 | SQL nama/status; nota lexical, parity, permutation |
| Fasa D | Verdict awal `tiada tag`; kumpulan bertindih | Keputusan historis stage1/2, P8–P10 bersumber; partition stage tepat dan baseline P15 | `DUF_RESULTS.md`, `SENSE_B_RESULTS.md`, `ISING_B_RESULTS.md`, SQL |
| Fasa D P12/P13/P16/P22 | Label boleh dibaca terlalu luas; warm-start | Guru/code, critic P13, erratum P16 dan prior warm-up dijelaskan | nota keputusan dan protocol P12–P22 |
| Fasa E | Setiap Pindaan satu run; S1b tiada verdict; Z1 muat | Run ringkasan terpilih, P38 dua/P45 sifar, S1b reading dan syarat topology; P46 belum tersenarai dalam DB | SQL tags, `1423334`, `32478bd`, `fa4d744` |
| Statistik dan backup | 33 tag; tier disamakan; tiada backup luar | 34 tag; tier/device dan missing tag diasingkan; backup luar tidak disahkan | SQL tags, `TRACKING_DECISION.md` |
| Review | Tiada audit DB | Query, partition 660, sumber verdict, batas dan provenance | Semakan Terra/Astra dalam fail ini |
