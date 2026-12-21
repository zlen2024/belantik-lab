"""Selaraskan skrip dengan masa perkataan ASR. Tulis build/timing.json, build/cues.json dan laporan sebutan build/speech_qa.json.
Audio ialah induk: tiada perubahan kelajuan. LEAD = senyap sebelum suara, TAIL = senyap selepas suara."""
import json, re, sys, wave
from difflib import SequenceMatcher
from pathlib import Path
import numpy as np
from script import scenes, speak

ROOT = Path(__file__).resolve().parents[1]; A = ROOT / "audio"; LEAD, TAIL = .9, 1.0
nm = lambda s: re.sub(r"[^a-z]", "", speak(s).lower())


def cues(text, lim=88):
    """Pecah beat kepada baris sarikata pada ayat, koma, kemudian ruang."""
    out = []
    for s in re.findall(r".+?[.?!:](?=\s|$)|.+$", text):
        s = s.strip()
        while len(s) > lim:
            mid = len(s) / 2 if len(s) < 2 * lim else lim * .85
            c = [m.start() + 1 for m in re.finditer(r"[,;] ", s) if 25 < m.start() < min(lim, len(s) - 20)] or [m.start() for m in re.finditer(" ", s) if m.start() <= lim]
            k = min(c, key=lambda i: abs(i - mid)); out.append(s[:k].strip()); s = s[k:].strip()
        if out and len(out[-1]) + len(s) < 42 and not out[-1].endswith(("?",)): out[-1] += " " + s
        else: out.append(s)
    return out


def silences(p):
    with wave.open(str(p)) as w: x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(float); sr = w.getframerate()
    n = int(sr * .02); e = np.sqrt((x[:len(x) // n * n].reshape(-1, n) ** 2).mean(1)); q = e < max(60, np.percentile(e, 90) * .03)
    o, i = [], 0
    while i < len(q):
        if q[i]:
            j = i
            while j < len(q) and q[j]: j += 1
            if j - i >= 8: o.append((i * .02, j * .02))
            i = j
        else: i += 1
    return o, len(x) / sr


def scene(name, beats):
    w = json.loads((A / f"{name}.words.json").read_text(encoding="utf-8")); sil, dur = silences(A / f"{name}.wav")
    h, ht = "", []
    for t, a, b in w:
        s = nm(t)
        for i in range(len(s)): ht.append(a + (b - a) * i / len(s))
        h += s
    cs = [(bi, c) for bi, b in enumerate(beats) for c in cues(b)]; g, st = "", []
    for _, c in cs: st.append(len(g)); g += nm(c)
    m = SequenceMatcher(None, g, h, autojunk=False); xs, ys = [0], [w[0][1]]
    for a, b, k in m.get_matching_blocks():
        if k >= 4:
            for d in (0, k - 1):
                if a + d > xs[-1]: xs.append(a + d); ys.append(max(ys[-1], ht[b + d]))
    xs.append(len(g)); ys.append(w[-1][2]); T = lambda i: float(np.interp(i, xs, ys)); out = []
    for k, (bi, c) in enumerate(cs):
        t = T(st[k]); new = k == 0 or cs[k - 1][0] != bi
        near = [(s, e) for s, e in sil if abs(e - t) < (1.2 if new else .45)]
        if near and k:
            s, e = max(near, key=lambda q: min(q[1] - q[0], .8) - .5 * abs(q[1] - t)); t = e - .08
        out.append([bi, c, t])
    for k in range(1, len(out)): out[k][2] = max(out[k][2], out[k - 1][2] + .3)
    end = w[-1][2]; res = []
    for k, (bi, c, t) in enumerate(out):
        nx = out[k + 1][2] - .04 if k + 1 < len(out) else min(dur, end + .3)
        res.append(dict(beat=bi, text=c, t0=round(t + LEAD, 3), t1=round(max(t + .5, nx) + LEAD, 3)))
    bt = [next(r["t0"] for r in res if r["beat"] == i) for i in range(len(beats))]; bt[0] = 0.0
    need = lambda r: len(speak(r["text"])) / 21      # masa baca minimum; pinjam daripada jiran yang longgar
    for k, r in enumerate(res):
        if k + 1 < len(res): r["t1"] = min(r["t1"], round(res[k + 1]["t0"] - .04, 3))
        for nb, a, b in ((k + 1, "t1", "t0"), (k - 1, "t0", "t1")):
            lack = need(r) - (r["t1"] - r["t0"])
            if lack > .05 and 0 <= nb < len(res):
                o = res[nb]; mv = min(lack, max(0, (o["t1"] - o["t0"]) - need(o))); sg = 1 if nb > k else -1
                r[a] = round(r[a] + sg * mv, 3); o[b] = round(o[b] + sg * mv, 3)
    qa, seg = [], [m2 for m2 in m.get_matching_blocks()]
    for i, b in enumerate(beats):
        lo = next(st[k] for k in range(len(cs)) if cs[k][0] == i); hi = next((st[k] for k in range(len(cs)) if cs[k][0] == i + 1), len(g))
        qa.append(round(sum(max(0, min(hi, a + k) - max(lo, a)) for a, _, k in seg) / (hi - lo), 2))
    return dict(dur=round(dur + LEAD + TAIL, 3), beats=bt), res, dict(ratio=round(m.ratio(), 3), beat=qa, sec=round(dur, 1))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); tm, cu, qa = {}, {}, {}
    for n, b in scenes().items():
        if not (A / f"{n}.words.json").exists(): print("tiada", n); continue
        tm[n], cu[n], qa[n] = scene(n, b); lo = [i for i, r in enumerate(qa[n]["beat"]) if r < .8]
        sp = np.diff(tm[n]["beats"] + [tm[n]["dur"]]); print(n, qa[n]["ratio"], f"{tm[n]['dur']:.1f}s", "rendah" if lo else "", lo, "beat pendek" if sp.min() < 2 else "")
    for f, d in (("timing", tm), ("cues", cu), ("speech_qa", qa)): (ROOT / "build" / f"{f}.json").write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    print("JUMLAH", round(sum(t["dur"] for t in tm.values()) / 60, 2), "minit")
