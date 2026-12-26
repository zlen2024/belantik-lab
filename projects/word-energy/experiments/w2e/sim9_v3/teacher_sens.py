"""Not part of the frozen rule: OOB with other seeds, and a bootstrap over words (pairs share words)."""
import json, numpy as np; from pathlib import Path; from scipy.stats import spearmanr
P = Path(__file__).resolve().parents[3]; O = P / ".tmp/tracks7/P2"; words = np.load(O / "q_all_7.npz")["words"].tolist(); ix = {w: i for i, w in enumerate(words)}
C = [f"L{l}_w{w}" for l in (7, 14, 21) for w in ("0.5", "1")]; dv = []
for n in ("mturk287", "simverb"):
    r = [l.split("\t") for l in (P / f"data/similarity_v4/clean/dev_{n}.tsv").read_text(encoding="utf8").splitlines()]; dv.append(tuple(map(np.array, zip(*[(ix[a], ix[b], float(g)) for a, b, g in r if a in ix and b in ix]))))
print("pairs", [len(d[0]) for d in dv]); sp = lambda f, g: 100 * spearmanr(f, g).statistic
for fam in ("", "nov3_"):
    F = [np.array([np.load(O / f"F_all/{n}.npz")[k] for n in ["old"] + [fam + c for c in C]]) for k in "ab"]
    for sd in (1, 2, 3):
        rg = np.random.default_rng(sd); D = []
        for _ in range(1000):
            I = [rg.integers(0, len(d[0]), len(d[0])) for d in dv]; s = np.mean([[sp(f[i], d[2][i]) for f in Fk] for Fk, d, i in zip(F, dv, I)], 0); b = 1 + int(np.argmax(s[1:])); D.append(np.mean([sp(Fk[b][m], d[2][m]) - sp(Fk[0][m], d[2][m]) for Fk, d, i in zip(F, dv, I) for m in [np.setdiff1d(np.arange(len(d[0])), i)]]))
        print(fam or "main", "OOB seed", sd, round(np.mean(D), 2), np.percentile(D, [2.5, 97.5]).round(2), flush=True)
    b = 1 + int(np.argmax(np.mean([[sp(f, d[2]) for f in Fk] for Fk, d in zip(F, dv)], 0)[1:])); rg = np.random.default_rng(0); D = []
    for _ in range(1000):                       # word weights multiply, pairs repeated accordingly
        v = []
        for Fk, (x, y, g) in zip(F, dv):
            u = np.unique(np.r_[x, y]); c = np.zeros(len(words), int); np.add.at(c, rg.choice(u, len(u)), 1); i = np.repeat(np.arange(len(x)), c[x] * c[y]); v.append(sp(Fk[b][i], g[i]) - sp(Fk[0][i], g[i]))
        D.append(np.mean(v))
    print(fam or "main", "word bootstrap, best cell, NOT selection-corrected", np.percentile(D, [2.5, 97.5]).round(2), flush=True)
