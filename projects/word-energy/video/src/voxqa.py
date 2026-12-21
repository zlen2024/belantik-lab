"""Semak setiap klip beat: padanan ASR dengan skrip, hujung ayat, nada dan persamaan suara. python voxqa.py"""
import json, re, sys
from difflib import SequenceMatcher
from pathlib import Path
from align import nm
from f0 import f0
from script import scenes
from voxjoin import load
sys.stdout.reconfigure(encoding="utf-8"); V = Path(__file__).resolve().parents[1] / "build/vox"; n = lo = 0; fs = []
for s, bs in scenes().items():
    for i, b in enumerate(bs):
        p = V / f"{s}_{i}.wav"
        if not p.exists(): continue
        w = json.loads(p.with_suffix(".words.json").read_text(encoding="utf-8")); t = " ".join(x[0] for x in w); g, h = nm(b), nm(t); n += 1
        m = SequenceMatcher(None, g, h, autojunk=False).ratio(); j = json.loads(p.with_suffix(".json").read_text()); hz = f0(load(p)); fs.append(hz)
        e = SequenceMatcher(None, g[-14:], h[-18:]).ratio(); a = SequenceMatcher(None, g[:14], h[:18]).ratio(); d = j["sec"] / j["want"]
        if m < .9 or e < .6 or a < .6 or not .82 < d < 1.4 or j["sim"] < .95: lo += 1; print(f"{s}_{i} padan {m:.2f} awal {a:.2f} hujung {e:.2f} tempoh x{d:.2f} sim {j['sim']} nada {hz:.0f}\n   SKRIP {b}\n   ASR   {t}")
fs.sort(); print(n, "beat,", lo, "perlu dilihat; nada", round(fs[0]), "median", round(fs[len(fs) // 2]), "maks", round(fs[-1]))
