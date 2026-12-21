# Word Energy: video dokumentari

Hasil siap ada dalam `out/`:

- `word_energy_documentary.mp4`: video 16:9, 1280×720, dengan penanda bab dan sarikata yang boleh dihidupkan
- `word_energy.srt`, `word_energy.vtt`: sarikata berasingan
- `chapters.txt`: senarai masa bab

Dokumen: [skrip narasi](NARRATION_SCRIPT.md) · [storyboard](STORYBOARD.md) · [source ledger](SOURCE_LEDGER.md) · [nota produksi](PRODUCTION_NOTES.md)

## Bina semula

Perlu: Python dengan `manim`, `google-genai`, `faster-whisper`, `modal`, `fonttools` dan `numpy`; ffmpeg; LaTeX; Node dengan `hyperframes`; font Segoe UI. Semua arahan Python dijalankan dari `src/`.

1. Edit narasi dan visual dalam `b01.py` hingga `b12.py`. Narasi berada dalam `self.say(...)`.
2. Babak S0101 hingga S0802: `python tts.py S0101 ...` (Gemini TTS; namakan babak yang berubah sahaja). Key dibaca daripada `~/.api-key-store.env` (`GEMINI_API_KEY...`).
   Babak S0803 hingga S1203: `modal run vox.py --ids S0803_0,...` (VoxCPM2 di Modal L4, berbayar), kemudian `python asr.py ../build/vox/*.wav`, `python voxqa.py`, `python numqa.py` dan `python voxjoin.py S0803 ...`. Jangan jalankan `tts.py` tanpa nama babak, kerana ia akan menulis ganti babak VoxCPM2.
3. `python asr.py ../audio/S0101.wav ...`: masa perkataan bagi fail audio baharu.
4. `python align.py`: jana `timing.json`, `cues.json` dan laporan sebutan.
5. `python render.py -q l --sheet S0101` untuk draf 480p, atau `-q f` untuk 720p. Helaian semakan berada dalam `build/sheet/`.
6. Kad bab: `python cards.py`, kemudian dari `cards/`: `npx hyperframes render -o ../build/cards.mp4 -f 24 -q delivery`.
7. `python assemble.py`, `python docs.py`, kemudian `python qa.py`.

`build/e1_pairs.json` mengandungi medan 900 spin bagi tiga pasangan perkataan. Ia dibaca daripada `experiments/w2e/ising_ensemble_v1/student.npz` dengan indeks `experiments/w2e/corpus103/vocab150k.json`, dan diperlukan oleh `b11.py`. Jangan padam.
