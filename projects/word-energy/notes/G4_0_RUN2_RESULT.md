# Keputusan G4-0 run 2: `g4_0_pass` (6 Disember 2026)

Spec: `SENSE_MECHANISM_GATE_PROTOCOL.md`, Pindaan 50a, 50b, 50c (teks beku, `spec_sha256` `d46424f19e76b8546d8d00afe0ff8fb6d5bdbbb5168ac0b2a641f7f9731b839b`). Tier: `thrml_simulator` / `remote_simulator` untuk lengan hibrid; `classical` untuk rujukan. Bukan cip fizikal.

- MLflow (tempatan): `96c1f5c5fa07413bb914dd46ffd17737`.
- `manifest_sha` `a218445b16d405a2bf93b707abb31f8fc55c62c00452581bc99013594c8b1ea0`, commit kod `faf1181` (tree dirty hanya `.gitignore`, `AGENT.md`, `notes/ASTRA_G4_0_RECHECK.md`).
- Data: WikiText-2 FIT, kunci `pw4_center` dan `pw4_cues` sahaja. SemCor, holdout dan PW-EVAL tidak dibaca. `mc` = `not_approved`.
- Persekitaran: thrml 0.1.4, jax 0.12.0.1, numpy 2.5.4; seed 17, 29, 43; T = 300.

## 1. Sejarah yang mesti dibaca bersama keputusan

1. **Run 1 ialah `g4_0_invalid`** (`paused_cost` selepas satu langkah hibrid; MLflow `0810f72494194238a2bcc6291ead713b`; arkib `.g4_0a_run1/`).
2. Run 2 dipradaftar semula (Pindaan 50c) **selepas** melihat masa dan satu `('update', 0)` daripada run 1, serta satu probe masa buta. Kunci RNG sama; semua stage dijalankan semula.
3. Hibrid run 2 terputus sekali: Windows Update memulakan semula laptop pada 3:24 pagi, 6 Disember (log sistem). Disambung pada t = 194 dengan kunci sama (50c §3.4(e)). 1,200 saat dicaj sebagai `lost_s`.

## 2. Keputusan setiap stage [Ukur]

| Stage | Keputusan |
|---|---|
| `dp` | ρ_dom = .4; sup 2.141×10⁻⁸ ≤ u_eff 1.157×10⁻⁷ |
| `parity` | 6,013 nilai r; 0 mismatch; 0 OOD |
| `smoke` | 48/48 sama (dengan/tanpa cache); `smoke_equal` terhadap `traj` t = 0: benar |
| `traj` | 207 trajektori klasik; 900/900 langkah hibrid `update` pada attempt 0 |
| `control` | `passed = true`; 160 baris; 0 hantar semula |
| `power` | 80 sel; L4b 2×10⁶ langkah (deskriptif) |
| `final` | `g4_0_pass`, `abandoned = false` |

### 2.1 Gate L1 (hibrid / had; had = 1.25 × max envelope, lantai 10⁻³ untuk Lm)

| Seed | D | G | Lm | Kalibrasi gagal |
|---|---|---|---|---|
| 17 | 0.787 / 1.543 | 0.0264 / 0.0591 | 0.0025 / 0.0085 | 0/20 |
| 29 | 0.776 / 1.686 | 0.0270 / 0.0597 | 0.0038 / 0.0063 | 0/20 |
| 43 | 0.973 / 1.832 | 0.0275 / 0.0604 | 0.0026 / 0.0049 | 0/20 |

### 2.2 Bacaan hibrid

43,200 bacaan: 43,151 `tested`, 36 `unresolved_by_design`, 13 `unresolved`. Tiada p < α\* = 2×10⁻⁷ (p minimum 0.0198). τ̂ maksimum 3.14; tiada τ̂ > 4. Amaran L4a tidak tercetus.

### 2.3 Lengan bias (sensitiviti gate)

η\* (η terkecil yang dikesan, bersama semua yang lebih besar, pada 3/3 seed, M = 3,200): **seragam ±0.2; setempat ±2.0**. Anjakan seragam ±0.05 dan ±0.1 serta setempat ±0.5 dan ±1.0 tidak memenuhi kriteria itu (satu pelanggaran Lm: seed 43, seragam +0.1). Ini bukan anggaran kuasa (3 seed).

### 2.4 Kanari `control`

- Tanpa CF pada T1, T2, T3: ditandakan 20/20 setiap satu, **semuanya tanpa penolakan statistik**.
- Dengan CF: ditandakan 0/80. Satu run T1 dengan CF `tested` tanpa penolakan tetapi ralat ≥ 0.02.
- Bacaan berdaftar T3 tanpa CF "bias disahkan oleh Rule A": 0.
- Semakan oracle F1: beza maksimum 7.8×10⁻¹⁶.

Tafsiran mengikut had 50b: kanari ialah ujian regresi pelaksanaan dan penapis τ̂, bukan bukti Rule A mengesan bias secara statistik.

### 2.5 Kuasa Rule A dan L4b (deskriptif)

- Pada anjakan logit |0.1| dan |0.2|, kuasa ≤ 0.001 pada semua r dan ρ yang diuji. Pada r = 0.01 dan 0.99, anjakan |0.8| pun ≤ 0.004. Kuasa tinggi hanya pada anjakan besar dan r pertengahan.
- L4b: 27 penolakan / 61,516,667 ujian (4.4×10⁻⁷) tanpa syarat; 0 / 45,970,514 dalam langkah yang lulus penjaga. L4b merangkumi ρ = .55, .7, .85 (di luar domain sijil ρ ≤ .4) dan posterior tekanan, jadi kadar tanpa syarat **tidak** boleh dibandingkan terus dengan α\* dan bukan percanggahan sijil DP. Tiada dakwaan CP.

## 3. Kos [Ukur, had atas `RATE_UPPER`]

Rekod `traj` (hibrid, termasuk `smoke` USD 0.009) USD 2.185 + `control` USD 0.0086 ⇒ **G4-0 run 2 ≈ USD 2.19** (had 4.0). Jumlah projek ≈ USD 7.29 (`project_prior_usd` 5.10 + 2.19; had 9.50). Belum disemak dengan papan pemuka Modal.

## 4. Apa yang dibenarkan dan tidak dibenarkan

**Dibenarkan [Inferens daripada gate beku]:** dalam simulator THRML, pada setup ini, latihan IB2 hibrid dengan PT+CF M3 kekal dalam envelope IID klasik bagi D, G dan Lm selama T = 300 pada tiga seed.

**Tidak dibenarkan:**
- tiada tuntutan cip fizikal, kelajuan, tenaga, semantik atau prestasi pada data tersimpan;
- tiada tuntutan bahawa sampler tidak berbias: bias di bawah η\* tidak diuji sebagai boleh dikesan, dan Rule A hampir tiada kuasa untuk anjakan kecil;
- tiada pemindahan kepada k > 2 atau Z1 (gate bergantung pada oracle, k ≤ 2);
- FIT-dev ialah data kalibrasi, bukan locked test.

Had penuh: 50a §10, had 50b, 50c §7. Andaian A1 (rantai Markov dua keadaan) ialah model stres dan tidak boleh disemak daripada satu jejak.

## 5. Artifak

`.g4_0a/` (diabaikan git; juga dilog ke MLflow: semua JSON stage dan `hybrid_state.pkl`). **Sandaran luar peranti belum dibuat**, termasuk `.g4_0a_run1/`.

| Fail | SHA-256 |
|---|---|
| `manifest.json` | `dd2e90283bc6d700105cb2e0886f35357cd2481133ea0d047ed95d9ec7d8dfbe` |
| `dp.json` | `ee0ca4118c3379b576b86d3632c7422daef8688dbd2394d27eb7d5904c9d28a5` |
| `parity.json` | `a92951ef09f9424c530d6ff9938c1651303bb963f5e621bed8c73cfbc7031fd3` |
| `smoke.json` | `18643fa5f062bb282f4e95ec70732ef31344756dff5f62ecf5fdf78062d599e6` |
| `traj.json` | `4ba6af5e75fbdb20c24754cc16e119ffcbcef7866a5b3811459a9b27120857af` |
| `control.json` | `7766cefdbf748de5b02b939457d4dd9721423cff788c0becba2af6bc328c4cba` |
| `power.json` | `29ad7ead824eff9c7b584323b0d96073cec52b4b1902ebce78eb12206a2fe048` |
| `final.json` | `858a820fd0254c5ba323cb04212fc633a5b97ae142d4b1f573fe5ff8ec2908e8` |

## 6. Seterusnya

G4-1, baseline, locked test dan HF terletak di bawah Pindaan 51 (belum ditulis, kos belum dianggar, tidak diluluskan).
