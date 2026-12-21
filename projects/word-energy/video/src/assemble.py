"""Cantum kad bab + babak + audio + sarikata + penanda bab -> out/.   python assemble.py [-q f|l]
Audio hanya dilaras kuatnya (gain tetap setiap babak); kelajuan suara tidak disentuh."""
import argparse, json, re, subprocess, sys, textwrap, wave
from pathlib import Path
import numpy as np
from align import LEAD
from chapters import CARD, CH
from script import scenes
ROOT = Path(__file__).resolve().parents[1]; B, O, SR, FPS = ROOT / "build", ROOT / "out", 48000, 24
run = lambda *c: subprocess.run([str(x) for x in c], check=True, capture_output=True)


def frames(p): return int(subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v", "-count_packets", "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", str(p)]).strip().strip(b","))


def voice(p):
    r = subprocess.run(["ffmpeg", "-hide_banner", "-i", str(p), "-af", "ebur128", "-f", "null", "-"], capture_output=True, text=True, encoding="utf-8").stderr
    g = -16.5 - float(re.findall(r"I:\s+(-?[\d.]+) LUFS", r)[-1])
    x = np.frombuffer(subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(p), "-af", f"volume={g}dB,aresample={SR * 2},alimiter=limit=0.74:level=false:attack=3,aresample={SR}", "-ar", str(SR), "-ac", "1", "-f", "f32le", "-"]), np.float32)
    return x, g


def chime(n):
    t = np.arange(n) / SR; y = np.zeros(n)
    for f, d, a in ((220, .3, .5), (329.63, .55, .4), (440, .8, .3)):
        u = np.clip(t - d, 0, None); y += a * np.sin(2 * np.pi * f * u) * np.exp(-u * 1.9) * np.clip(u / .03, 0, 1)
    return (.07 * y * np.clip((n / SR - t) / .5, 0, 1)).astype(np.float32)


ts = lambda t, s=",": f"{int(t // 3600):02}:{int(t // 60 % 60):02}:{int(t % 60):02}{s}{int(round(t % 1 * 1000)) % 1000:03}"

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    q = argparse.ArgumentParser(); q.add_argument("-q", default="f"); q.add_argument("--remux", action="store_true", help="guna semula strim video sedia ada"); a = q.parse_args(); O.mkdir(exist_ok=True)
    cues = json.loads((B / "cues.json").read_text(encoding="utf-8")); names = list(scenes()); parts = []
    for k, title, _ in CH:
        parts.append(("card", k, title)); parts += [("scene", n, title) for n in names if int(n[1:3]) == k]
    f, t, au, sub, chap, log, inp = 0, 0.0, [], [], [], [], []
    for kind, key, title in parts:
        if kind == "card":
            n = int(CARD * FPS); inp.append((B / "cards.mp4", (key - 1) * CARD, CARD)); chap.append([f / FPS, f"Bab {key}: {title}"]); au.append(chime(int(n / FPS * SR)))
        else:
            p = B / f"clip_{a.q}" / f"{key}.mp4"; n = frames(p); x, g = voice(ROOT / "audio" / f"{key}.wav"); m = round(n / FPS * SR) if a.q == "f" else None
            m = m or round(n / 15 * SR); lead = int(LEAD * SR); assert lead + len(x) <= m + SR // 10, (key, lead + len(x), m)
            y = np.zeros(m, np.float32); y[lead:lead + len(x)] = x[:m - lead]; au.append(y); inp.append((p, None, None)); t0 = f / FPS
            sub += [(t0 + c["t0"], t0 + c["t1"], c["text"]) for c in cues[key]]; log.append((key, round(t0, 2), round(n / FPS, 2), round(g, 1)))
            if a.q != "f": n = round(n / 15 * FPS)
        f += n
    total = f / FPS; z = np.concatenate(au); w16 = (np.clip(z, -1, 1) * 32767).astype(np.int16)
    with wave.open(str(B / "mix.wav"), "wb") as w: w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes(w16.tobytes())
    def wrap(s):
        w = 46 if len(s) > 46 else 99
        while len(textwrap.wrap(s, w)) > 2: w += 1
        return "\n".join(textwrap.wrap(s, w))
    (O / "word_energy.srt").write_text("\n".join(f"{i}\n{ts(s)} --> {ts(e)}\n{wrap(x)}\n" for i, (s, e, x) in enumerate(sub, 1)), encoding="utf-8")
    (O / "word_energy.vtt").write_text("WEBVTT\n\n" + "\n".join(f"{ts(s, '.')} --> {ts(e, '.')}\n{wrap(x)}\n" for s, e, x in sub), encoding="utf-8")
    ends = [c[0] for c in chap[1:]] + [total]
    (B / "meta.txt").write_text(";FFMETADATA1\ntitle=Word Energy: mencari makna melalui tenaga\nlanguage=msa\n" + "".join(f"[CHAPTER]\nTIMEBASE=1/1000\nSTART={int(s * 1000)}\nEND={int(e * 1000)}\ntitle={n}\n" for (s, n), e in zip(chap, ends)), encoding="utf-8")
    (O / "chapters.txt").write_text("\n".join(f"{int(s // 60):02}:{int(s % 60):02} {n}" for s, n in chap) + "\n", encoding="utf-8")
    (B / "manifest.json").write_text(json.dumps(dict(total=total, chapters=chap, scenes=log), ensure_ascii=False, indent=1), encoding="utf-8")
    lst = "".join(f"file '{p.as_posix()}'\n" + (f"inpoint {s}\noutpoint {s + d}\n" if s is not None else "") for p, s, d in inp); (B / "list.txt").write_text(lst, encoding="utf-8")
    vid = B / "video.mp4"
    if not a.remux:
        run("ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", B / "list.txt", "-an", "-vf", f"fps={FPS},scale=1280:720,format=yuv420p", "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-tune", "animation", "-g", "96", vid)
    run("ffmpeg", "-v", "error", "-y", "-i", vid, "-i", B / "mix.wav", "-i", O / "word_energy.srt", "-i", B / "meta.txt", "-map", "0:v", "-map", "1:a", "-map", "2:s", "-map_metadata", "3", "-map_chapters", "3",
        "-c:v", "copy", "-movie_timescale", "1000", "-c:a", "aac", "-b:a", "128k", "-c:s", "mov_text", "-metadata:s:s:0", "language=msa", "-metadata:s:a:0", "language=msa", "-disposition:s:0", "default", "-movflags", "+faststart", O / "word_energy_documentary.mp4")
    print("siap", ts(total), len(sub), "sarikata")
