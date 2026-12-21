"""Semak sebutan nombor: bandingkan turutan digit skrip dengan ASR; yang meragukan ditranskrip semula dengan model medium.
python numqa.py [beat ...]"""
import json, re, sys
from pathlib import Path
from script import scenes, speak, SAT
from asr import load
sys.stdout.reconfigure(encoding="utf-8"); V = Path(__file__).resolve().parents[1] / "build/vox"
W = {w: str(i) for i, w in enumerate(SAT)} | {"sifar": "0", "sepuluh": "10", "sebelas": "11", "one": "1", "two": "2"}
KEEP = {"belas", "puluh", "ratus", "ribu", "juta", "seratus", "seribu"}


def dig(s):
    """Token nombor dalam bentuk sebutan, supaya '0 .1816' dan 'kosong perpuluhan satu lapan...' setara."""
    s = re.sub(r"(?<=\d)[\s.,-]+(?=\d)", " ", s); s = re.sub(r"\.(?=\d)", " ", s)
    raw = re.findall(r"\d+|[a-z]+", s.lower()); o = ""
    for t in raw:
        if t.isdigit(): o += t
        elif t in W: o += W[t]
    return o


if __name__ == "__main__":
    items = {f"{s}_{i}": b for s, v in scenes().items() for i, b in enumerate(v) if (V / f"{s}_{i}.wav").exists()}; bad = {}
    for k, b in items.items():
        t = " ".join(x[0] for x in json.loads((V / f"{k}.words.json").read_text(encoding="utf-8")))
        a, c = dig(re.sub(r"(?<=\d),(?=\d{3})", "", b)), dig(t)
        if (k in sys.argv[1:]) or (a != c and not sys.argv[1:]): bad[k] = (b, a, c)
    print(len(items), "beat,", len(bad), "turutan digit berbeza (small)")
    from faster_whisper import WhisperModel
    m = WhisperModel("medium", device="cpu", compute_type="int8", cpu_threads=10)
    for k, (b, a, c) in bad.items():
        t = " ".join(x.text.strip() for x in m.transcribe(load(str(V / f"{k}.wav")), language="ms", beam_size=5, condition_on_previous_text=False)[0]); d = dig(t)
        print(("SAMA  " if d == a else "SEMAK ") + k, "" if d == a else f"{a} | {d}\n   SKRIP {b}\n   ASR   {t}", flush=True)
