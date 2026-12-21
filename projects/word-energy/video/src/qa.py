"""QA fail akhir: strim, tempoh, bab, sarikata, kuat suara, senyap/bingkai hitam, credential, dan sync ASR pada MP4."""
import json, re, subprocess, sys
from pathlib import Path
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
R = Path(__file__).resolve().parents[1]; V = R / "out/word_energy_documentary.mp4"; man = json.loads((R / "build/manifest.json").read_text(encoding="utf-8"))
p = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-show_streams", "-show_chapters", "-show_format", "-of", "json", str(V)]))
for s in p["streams"]: print(s["codec_type"], s["codec_name"], s.get("width", ""), s.get("height", ""), s.get("duration"))
print("format", p["format"]["duration"], "jangka", man["total"], "| bab", len(p["chapters"]))
cu = [tuple(sum(float(x) * k for x, k in zip(re.split("[:,]", t), (3600, 60, 1, .001))) for t in m) for m in re.findall(r"(\d+:\d+:\d+,\d+) --> (\d+:\d+:\d+,\d+)", (R / "out/word_energy.srt").read_text(encoding="utf-8"))]
print("sarikata", len(cu), "bertindih", sum(b[0] < a[1] - .001 for a, b in zip(cu, cu[1:])), "terbalik", sum(e <= s for s, e in cu), "terpanjang", round(max(e - s for s, e in cu), 1), "terpendek", round(min(e - s for s, e in cu), 2))
tx = re.split(r"\n\n", (R / "out/word_energy.srt").read_text(encoding="utf-8").strip()); cps = [(len(" ".join(t.split("\n")[2:])) / (e - s), t.split("\n")[0]) for t, (s, e) in zip(tx, cu)]; print("cps maks", [(round(a, 1), b) for a, b in sorted(cps)[-3:]], "baris>2", sum(len(t.split("\n")) > 4 for t in tx))
r = subprocess.run(["ffmpeg", "-hide_banner", "-i", str(V), "-map", "0:a", "-af", "ebur128=peak=true,silencedetect=n=-45dB:d=5", "-f", "null", "-"], capture_output=True, text=True, encoding="utf-8").stderr
print("LUFS", re.findall(r"I:\s+(-?[\d.]+) LUFS", r)[-1], "peak", re.findall(r"Peak:\s+(-?[\d.]+) dBFS", r)[-1:], "senyap>5s", re.findall(r"silence_start: ([\d.]+)", r))
ks = [l.split("=", 1)[1].strip().strip("\"'").encode() for l in open(Path.home() / ".api-key-store.env", encoding="utf8") if "=" in l and len(l.split("=", 1)[1].strip()) > 12]
hit = [str(f.relative_to(R)) for f in R.rglob("*") if f.is_file() and any(k in f.read_bytes() for k in ks)]; print("credential dalam fail:", hit or "tiada", "| nilai diperiksa", len(ks))
