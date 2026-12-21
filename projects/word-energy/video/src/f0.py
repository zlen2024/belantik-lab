"""Nada median (Hz) bagi WAV 24 kHz. python f0.py fail.wav ..."""
import sys
import numpy as np
from voxjoin import load


def f0(x):
    r = []
    for i in range(0, len(x) - 1200, 2400):
        y = x[i:i + 1200] - x[i:i + 1200].mean()
        if y.std() < .02: continue
        a = np.correlate(y, y, "full")[1199:]; k = 80 + a[80:340].argmax()
        if a[k] > .5 * a[0]: r.append(24000 / k)
    return float(np.median(r)) if r else 0


if __name__ == "__main__":
    for p in sys.argv[1:]: x = load(p); print(p[-18:], round(f0(x)), "Hz", round(len(x) / 24000, 1), "s")
