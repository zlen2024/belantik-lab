"""Counts only: how many MEN / SimLex-999 / WordSim-353 pairs have both words in the top V, and how often words are updated. No model, no similarity score is used."""
import json, zipfile, numpy as np
from pathlib import Path
from pipe import Pairs, HERE
R = HERE.parents[2] / "experiments"; ix = {str(w): i for i, w in enumerate(np.load(HERE / "vocab.npz")["words"])}; big = len(ix)
S = {"MEN": [l.split()[:2] for l in (R / "gaussian_benchmark/data/MEN.txt").read_text(encoding="utf8").splitlines() if l.strip()],
     "SimLex": [l.split("\t")[:2] for l in zipfile.ZipFile(R / "gaussian_benchmark/data/SimLex-999.zip").read("SimLex-999/SimLex-999.txt").decode().splitlines()[1:] if l.strip()],
     "WordSim": [l.split("\t")[:2] for l in (R / "wordsim353_source.tsv").read_text(encoding="utf8").splitlines() if l.strip() and l[0] != "#"]}
old = {str(w) for w in np.load("../sgns_spin_v1/runs/data.npz")["words"]}; out = {}
for k, v in S.items():
    r = [max(ix.get(a.lower().strip(), big), ix.get(b.lower().strip(), big)) for a, b in v]; out[k] = {"pairs": len(v), "old_V1000": sum(a.lower() in old and b.lower() in old for a, b in v)} | {V: int(sum(x < V for x in r)) for V in (1000, 2000, 5000, 10000, 20000, 30000)}; print(k, out[k])
out["updates"] = {}
for V in (1000, 5000, 10000, 30000):
    P = Pairs(V); s = P.s; cnt = np.bincount(np.asarray(s[:20_000_000]), minlength=65536)[:V].astype(float); p = cnt / cnt.sum(); q = p + 5 * P.noise            # expected updates per positive: centre p, context p + 5 noise
    # positives needed so that the 1st percentile word gets N centre draws
    r = dict(tokens_in_stream=int((s[:20_000_000] < V).sum()), stream=len(s), directed_pairs=P.pair_mass(), centre_per_million_pos={n: round(float(np.percentile(p, x) * 1e6), 1) for n, x in (("p1", 1), ("p10", 10), ("p50", 50))}, context_per_million_pos={n: round(float(np.percentile(q, x) * 1e6), 1) for n, x in (("p1", 1), ("p10", 10), ("p50", 50))})
    for B in (256, 1024):   # share of positives whose centre word is drawn by another positive in the same batch; same for context rows (positives and negatives)
        r[f"collide_B{B}"] = dict(centre=round(float((p * (1 - (1 - p) ** (B - 1))).sum()), 3), max_centre=round(float(p.max() * B), 1), context=round(float((q / 6 * (1 - np.exp(-B * q))).sum()), 3), max_context=round(float(q.max() * B), 1))
    out["updates"][V] = r; print(V, r, flush=True)
(HERE / "coverage.json").write_text(json.dumps(out, indent=1))
