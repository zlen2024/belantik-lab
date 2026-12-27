"""Join clips + narration -> out/energy_embedding_480p.mp4 with chapters, plus a separate .srt."""
import json, subprocess, wave
from pathlib import Path
R = Path(__file__).resolve().parents[1]; B, O = R / "build", R / "out"; LEAD = .9
NAMES = dict(S01="Thermodynamic computing", S02="Chip Z1", S03="Ising model", S04="Masalah dense matrix", S05="Skip-gram dan Word2Vec", S06="Permainan sama, dengan spin", S06b="Apa berlaku di atas chip", S07="Belajar daripada sampel", S07b="Menonton model belajar", S08="Energy embedding", S08b="Landscape 3D", S08c="Inference", S09="Keputusan", S10="Terbukti dan belum")
CH = [k for k in NAMES if (B / "clip_l" / f"{k}.mp4").exists()]; N = len(CH)
run = lambda *a: subprocess.run(["ffmpeg", "-v", "error", "-y", *map(str, a)], check=True)
dur = lambda f: float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(f)]))
cu = json.loads((B / "cues.json").read_text(encoding="utf-8")); (B / "seg").mkdir(exist_ok=True); t = 0; n = 0; srt = []; meta = [";FFMETADATA1", "title=Daripada gegaran elektron kepada energy embedding"]
ts = lambda x: "%02d:%02d:%02d,%03d" % (x // 3600, x // 60 % 60, x % 60, round(x % 1 * 1000) % 1000)
ps = []
for i, c in enumerate(CH, 1):
    s = c; v = B / "clip_l" / f"{s}.mp4"; d = round(dur(v) * 30) / 30; o = B / "seg" / f"{s}.wav"
    ps.append(subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-i", str(R / "audio" / f"{s}.wav"), "-af", f"adelay={int(LEAD * 1000)},apad=whole_dur={d}", "-t", f"{d:.4f}", "-ar", "48000", str(o)]))
    for q in cu[s]: n += 1; srt.append(f"{n}\n{ts(t + q['t0'])} --> {ts(t + q['t1'])}\n{q['text']}\n")
    meta += ["[CHAPTER]", "TIMEBASE=1/1000", f"START={int(t * 1000)}", f"END={int((t + d) * 1000)}", f"title={NAMES[c]}"]; t += d
assert not any(p.wait() for p in ps)
(B / "v.txt").write_text("".join(f"file 'clip_l/{c}.mp4'\n" for c in CH)); (B / "a.txt").write_text("".join(f"file 'seg/{c}.wav'\n" for c in CH))
(B / "meta.txt").write_text("\n".join(meta), encoding="utf-8"); S = O / "energy_embedding_ms.srt"; S.write_text("\n".join(srt), encoding="utf-8"); F = O / "energy_embedding_480p.mp4"
run("-f", "concat", "-i", B / "v.txt", "-f", "concat", "-i", B / "a.txt", "-i", B / "meta.txt", "-map", "0:v", "-map", "1:a", "-map_metadata", 2, "-map_chapters", 2, "-c:v", "copy", "-af", "loudnorm=I=-16:TP=-1.5:LRA=11", "-ar", 48000, "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", F)
print(F, round(dur(F), 2), "expected", round(t, 2), round(F.stat().st_size / 1e6, 1), "MB")
