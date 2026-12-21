"""Transkrip + masa perkataan bagi setiap WAV. python asr.py fail.wav ...  -> fail.words.json"""
import json, subprocess, sys
from pathlib import Path
import numpy as np
from faster_whisper import WhisperModel
sys.stdout.reconfigure(encoding="utf-8")


def load(f):
    return np.frombuffer(subprocess.check_output(["ffmpeg", "-v", "error", "-i", f, "-ac", "1", "-ar", "16000", "-f", "s16le", "-"]), np.int16).astype(np.float32) / 32768


if __name__ == "__main__":
    m = None
    for f in sys.argv[1:]:
        o = Path(f).with_suffix(".words.json")
        if o.exists() and o.stat().st_mtime > Path(f).stat().st_mtime: continue
        m = m or WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=5)
        s, _ = m.transcribe(load(f), language="ms", beam_size=2, word_timestamps=True, condition_on_previous_text=False)
        w = [[x.word.strip(), round(x.start, 2), round(x.end, 2)] for g in s for x in g.words]
        o.write_text(json.dumps(w, ensure_ascii=False), encoding="utf-8"); print(f, "\n ", " ".join(x[0] for x in w), flush=True)
