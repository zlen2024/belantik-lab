"""Render babak secara selari. python render.py [-q l|f] [-j 3] [--sheet] [Babak ...]
-q l = draf 480p15, -q f = akhir 720p24. Folder media berasingan bagi setiap babak (elak perlumbaan fail TeX)."""
import argparse, glob, json, os, re, shutil, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SRC = Path(__file__).resolve().parent; ROOT = SRC.parent; B = ROOT / "build"
Q = {"l": ["-r", "854,480", "--fps", "30"], "f": ["-r", "1280,720", "--fps", "24"]}


def find():
    return {m: Path(f).stem for f in sorted(glob.glob(str(SRC / "b[0-9]*.py"))) for m in re.findall(r"^class (S\w+)\(Doc\)", open(f, encoding="utf-8").read(), re.M)}


def one(s, mod, q):
    md = B / f"media_{q}" / s; md.mkdir(parents=True, exist_ok=True)
    r = subprocess.run([sys.executable, "-m", "manim", *Q[q], "--format=mp4", "--disable_caching", "--media_dir", str(md), "--progress_bar", "none", "-v", "ERROR", f"{mod}.py", s],
                       cwd=SRC, capture_output=True, text=True, encoding="utf-8", errors="replace")
    out = B / f"clip_{q}" / f"{s}.mp4"; out.parent.mkdir(exist_ok=True)
    v = [p for p in md.rglob(f"{s}.mp4") if "partial" not in str(p)]
    if r.returncode or not v: return s, False, (r.stdout + r.stderr)[-2500:]
    shutil.copy(v[0], out); shutil.rmtree(md, ignore_errors=True)
    lag = json.loads((B / f"lag_{s}.json").read_text()); w = [l for l in r.stdout.splitlines() if "AMARAN" in l]
    return s, True, f"lag={lag} {' '.join(w)}"


def sheet(s, q):
    """Satu bingkai sebelum setiap beat berakhir."""
    f = B / f"clip_{q}" / f"{s}.mp4"; tj = B / "timing.json"; tm = json.loads(tj.read_text(encoding="utf-8")).get(s) if tj.exists() else None
    d = float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(f)]))
    ts = [t - .25 for t in tm["beats"][1:]] + [d - .4] if tm else [d * (i + 1) / 12 - .2 for i in range(12)]
    n = len(ts); tmp = B / "fr" / s; shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir(parents=True)
    for i, t in enumerate(ts):
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{t:.2f}", "-i", str(f), "-frames:v", "1", "-vf", "scale=720:-1", str(tmp / f"{i:02d}.png")], check=True)
    (B / "sheet").mkdir(exist_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(tmp / "%02d.png"), "-vf", f"tile=3x{-(-n // 3)}:padding=6", "-frames:v", "1", str(B / "sheet" / f"{s}.png")], check=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    a = argparse.ArgumentParser(); a.add_argument("-q", default="l"); a.add_argument("-j", type=int, default=3); a.add_argument("--sheet", action="store_true"); a.add_argument("s", nargs="*")
    a = a.parse_args(); al = find(); bad = 0
    with ThreadPoolExecutor(a.j) as ex:
        for s, ok, msg in ex.map(lambda s: one(s, al[s], a.q), a.s or list(al)):
            print(s, "OK" if ok else "GAGAL", msg, flush=True); bad += not ok
            if ok and a.sheet: sheet(s, a.q)
    sys.exit(bad)
