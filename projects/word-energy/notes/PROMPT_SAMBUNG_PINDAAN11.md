# Prompt sambung: Pindaan 11 (Ising B, pengoptimuman sahaja)

> Salin semua di bawah garisan ke chat baharu Claude Code. Mulakan chat dari `<WORKSPACE>` supaya `AGENT.md` dimuatkan.

---

Sambung kerja Word Energy pada cabang `sense-mechanism-gate`. Commit terakhir ialah `00c39d3`. Root projek ialah `projects/word-energy`. Terangkan kepada aku dalam BM yang mudah (layman). Kerja secara autonomi, dan tanya aku hanya untuk keputusan arah yang besar.

## Konteks ringkas

- **B** (campuran klasik sense → cue, Pindaan 9) **lulus** R3 dan R4.
- **IB** (Ising B: selector spin `h = ±1` + code Ising6 per cue, Pindaan 10) **gagal R3 0/3**.
  - Run gate: `c40657b86c924543b02c814518d4d7d6`.
  - AUC_bal 50:50 = .62–.66, ambang .747.
  - CE IB1 − IB2 negatif, jadi gate (ii) gagal.
- **Critic Claude** (`notes/ISING_B_CRITIC.md`) dan **audit Astra** (`notes/ASTRA_ISING_B_AUDIT.md`) bersetuju:
  - kegagalan **bukan bug, bukan `tanh` tepu, dan bukan kapasiti** (emisi Ising6 yang difit pada taburan sebenar memberi AUC ≈ .985);
  - puncanya **pengoptimuman / init**: κ init .01·N, gradient κ 32–47× lebih kecil daripada `a`, code cue rawak dengan `b_c = 0`, dan satu komponen menyerap marginal sebelum selector aktif.
- Perbandingan kedua-dua audit ada dalam `notes/ISING_B_RESULTS.md`, bahagian akhir.

## Keputusan aku

Pradaftar **Pindaan 11** dengan **dua arm dalam satu pradaftar**, kemudian jalankan R3.

| Arm | Peranan | Perubahan berbanding Pindaan 10 |
|---|---|---|
| **IB2-ws** | **utama** (yang menentukan gate) | Warm start code cue + `b_c` daripada checkpoint IB1 R3 yang telah dilatih bagi seed yang sama. Init κ, lr, bilangan update, objektif dan semua yang lain kekal. |
| **IB2-wsk** | sekunder | Warm start yang sama + init κ lebih besar + R restart tetap, dipilih per seed menggunakan **loss TRAIN sahaja**. Nilai κ dan R ditetapkan dalam pindaan sebelum run. |

**Kekal untuk kedua-dua arm:**
- keluarga model IB2 (Ising6, `tanh`) dan objektif LOO;
- data sintetik `949e330871cf411db861e4129bcc2eb3`;
- pasangan, seed 17/29/43, dan gate R3 (i)–(iii) dengan ambang yang sama;
- bajet update setiap restart.

**Aturan bacaan (bekukan sebelum run):**

| IB2-ws | IB2-wsk | Bacaan | R4? |
|---|---|---|---|
| lulus | apa-apa | Init code cue ialah punca utama (H_opt disokong) | Ya, guna IB2-ws |
| gagal | lulus | Perlu juga κ besar atau restart | Ya, guna IB2-wsk, dilabel "resipi berbilang perubahan" |
| gagal | gagal | H_opt dilemahkan | Tidak; seterusnya pindaan berasingan IB8 atau beberapa blok leaf |

Rekod kos latihan IB1 (warm start) secara berasingan dalam MLflow.

## Langkah

1. Baca:
   - `notes/SENSE_MECHANISM_GATE_PROTOCOL.md` (Pindaan 10);
   - `notes/ISING_B_RESULTS.md`, `notes/ISING_B_CRITIC.md` dan `notes/ASTRA_ISING_B_AUDIT.md`;
   - `word_energy/ising_selector_b.py` dan `scripts/run_ising_b.py`;
   - `tests/test_ising_selector_b.py`.
2. Tulis **Pindaan 11** dalam protocol, termasuk nilai κ dan R yang tepat bagi IB2-wsk serta aturan bacaan di atas. **Commit sebelum menulis kod atau run apa-apa.**
3. Laksanakan warm start dan restart dalam `scripts/run_ising_b.py`, tanpa mengubah kod model. Tambah ujian, contohnya:
   - warm start memuat parameter IB1 dengan tepat;
   - pemilihan restart hanya membaca loss TRAIN.

   Jalankan `.venv/Scripts/python -m unittest tests.test_ising_selector_b`. **Commit kod sebelum run.**
4. Jalankan R3 untuk kedua-dua arm. Log ke MLflow melalui `tracking_uri()`, eksperimen `word-energy-sense-mechanism-gate`, dengan medan run contract penuh daripada AGENT.md.
5. Tulis keputusan dalam `notes/ISING_B_RESULTS.md` (bahagian Pindaan 11), kemudian commit.
6. Jika keputusan gagal atau samar, jalankan **critic checkpoint dengan Lean** mengikut AGENT.md.
7. Jika R3 lulus, **berhenti dan tanya aku** sebelum R4.

## Kekangan

- **Jangan buka SemCor**, termasuk 70 fail outer-reserved, dan jangan sentuh holdout, test, PW-EVAL atau GATE.
- Tiada tuning pada data penilaian. Pemilihan restart menggunakan loss TRAIN sahaja.
- Tiada cloud berbayar atau hardware.
- Jangan ubah verdict Pindaan 10 (`ib_cannot_recover_known_senses`).
- Nota dalam BM dengan istilah teknikal Inggeris. Tag setiap dakwaan sebagai [Ukur], [Lean] atau [Inferens].
- Commit pada `sense-mechanism-gate` sahaja. **Jangan push.**
