# Video: daripada gegaran elektron kepada energy embedding
14 babak, 14.7 minit, 480p, Bahasa Melayu (Gemini TTS). Audio ialah induk; visual ikut masa perkataan.

Data sebenar: `src/record.py` (Gibbs sampling model terbitan, 271 spin) dan `src/replay.py` (ulangan latihan gradient tepat, seed 0, data sama; hanya untuk menunjukkan learning, bukan keputusan baharu). `src/terra.py` melukis landscape 3D daripada energy 5,000 perkataan; permukaan dilicinkan, bola ialah gambaran.

Urutan: `record.py`, `replay.py` (guna `.venv`), `tts.py`, `asr.py`, `align.py`, `render.py --sheet`, `assemble.py`.
