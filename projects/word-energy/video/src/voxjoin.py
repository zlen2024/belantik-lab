"""Cantum klip beat VoxCPM2 (build/vox) kepada satu WAV setiap babak. Hanya potong senyap hujung, samakan kuat setiap beat
dan tambah jeda; kelajuan dan nada tidak disentuh. python voxjoin.py [--out DIR] [Babak ...]"""
import argparse, json, sys, wave
from pathlib import Path
import numpy as np
from script import scenes
R = Path(__file__).resolve().parents[1]; SR = 24000; GAP = .55


def load(p):
    with wave.open(str(p)) as w: assert w.getframerate() == SR and w.getnchannels() == 1; return np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(float) / 32768


def rms(x):
    n = SR // 50; e = np.sqrt((x[:len(x) // n * n].reshape(-1, n) ** 2).mean(1)); return e


def trim(x):
    e = rms(x); on = np.flatnonzero(e > max(.003, np.percentile(e, 90) * .04)); n = SR // 50
    x = x[max(0, on[0] * n - SR // 25):min(len(x), (on[-1] + 1) * n + SR * 12 // 100)].copy(); f = SR // 100
    x[:f] *= np.linspace(0, 1, f); x[-f:] *= np.linspace(1, 0, f); return x


def level(x): e = rms(x); return np.sqrt((e[e > np.percentile(e, 90) * .15] ** 2).mean())


if __name__ == "__main__":
    q = argparse.ArgumentParser(); q.add_argument("--out", default=str(R / "audio")); q.add_argument("--vox", default=str(R / "build/vox")); q.add_argument("s", nargs="*"); a = q.parse_args(); O = Path(a.out); O.mkdir(parents=True, exist_ok=True)
    for n, b in scenes().items():
        if a.s and n not in a.s: continue
        fs = [Path(a.vox) / f"{n}_{i}.wav" for i in range(len(b))]; miss = [f.name for f in fs if not f.exists()]
        if miss: print(n, "TIADA", miss); sys.exit(1)
        xs = [trim(load(f)) for f in fs]; parts = []
        for i, x in enumerate(xs): parts += ([np.zeros(int(GAP * SR))] if i else []) + [x * .085 / level(x)]
        y = np.concatenate(parts); pk = np.abs(y).max(); y *= min(1, .89 / pk)
        with wave.open(str(O / f"{n}.wav"), "wb") as w: w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes((y * 32767).astype(np.int16).tobytes())
        m = [json.loads(f.with_suffix(".json").read_text()) for f in fs]
        (O / f"{n}.json").write_text(json.dumps(dict(model="openbmb/VoxCPM2 (voxcpm 2.0.3, Modal L4)", voice="klon rujukan audio/ref.wav", sec=round(len(y) / SR, 2), seeds=[k["seed"] for k in m], sim=[k["sim"] for k in m])))
        print(n, f"{len(y) / SR:.1f}s", "sim min", min(k["sim"] for k in m))
