"""python score.py {dev|all}. DEV scores only, rules in FROZEN.md. Writes res_{mode}.json; for all also teacher_v3 candidates' numbers."""
import sys, json, time; t0 = time.time(); from pathlib import Path; import numpy as np; from scipy.stats import rankdata; from scipy.linalg import eigh
P = Path("C:/Users/MuhamadDanielHakimiB/Desktop/master/projects/word-energy"); O = P / ".tmp/tracks7/P2"; mode = sys.argv[1]; R = P / "experiments/w2e/sim9_v1/runs"
un = lambda x: x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9); cen = lambda E: un(E - E.mean(0))
z = np.load(R / "src.npz"); all_ = z["words"].tolist(); at = {w: i for i, w in enumerate(all_)}; Q = {l: np.load(O / f"q_{mode}_{l}.npz") for l in (7, 14, 21)}; words = Q[7]["words"].tolist(); row = np.array([at[w] for w in words]); ix = {w: i for i, w in enumerate(words)}
S = {k: cen(un(z[k][row].astype(np.float32))) for k in ("gnews", "v3", "wide")}; assert all(Q[l]["words"].tolist() == words for l in Q)
def blk(k):                                    # keep one Qwen layer in memory at a time
    if k not in S: [S.pop(q) for q in Q if q in S]; S[k] = cen(un(Q[k]["X"].astype(np.float32)))
    return S[k]
def make(w):                                   # PCA-300, power .5 of the weighted concatenation (Gram summed block by block to save memory)
    n = np.sqrt(sum(v * v for v in w.values())); Y = np.concatenate([blk(k) * np.float32(v / n) for k, v in w.items()], 1).astype(np.float32); Y -= Y.mean(0); d = Y.shape[1]; e, v = eigh(Y.T @ Y, subset_by_index=[max(0, d - 300), d - 1]); v = v[:, ::-1]; s = np.sqrt(np.maximum(e[::-1][:300], 1e-9)); return un((Y @ v) * (s / s[0]) ** -.5)
dv = []; rg = np.random.default_rng(0)
for n in ("mturk287", "simverb"):
    r = [l.split("\t") for l in (P / f"data/similarity_v4/clean/dev_{n}.tsv").read_text(encoding="utf8").splitlines()]; a, b, g = map(np.array, zip(*[(ix[a], ix[b], float(g)) for a, b, g in r if a in ix and b in ix])); dv.append((a, b, g, rg.integers(0, len(a), (2000, len(a)))))
rho = lambda x, y: (lambda p, q: 100 * (p * q).sum(-1) / np.sqrt((p * p).sum(-1) * (q * q).sum(-1)))(*[(lambda t: t - t.mean(-1, keepdims=True))(rankdata(t, axis=-1)) for t in (x, y)])
OLD = dict(gnews=1, v3=1, wide=.7); NO = dict(gnews=1, wide=.7); C = {"old": OLD, "old_nov3": NO, "gnews": dict(gnews=1)} | {f"L{l}_alone": {l: 1} for l in Q} | {f"L{l}_w{w}": OLD | {l: w} for l in Q for w in (.5, 1)} | {f"nov3_L{l}_w{w}": NO | {l: w} for l in Q for w in (.5, 1)}
F, T = {}, {}
CA = O / f'F_{mode}'; CA.mkdir(exist_ok=True)
for n, w in sorted(C.items(), key=lambda t: max([k for k in t[1] if k in Q] or [0])):
    if (CA / f'{n}.npz').exists(): q = np.load(CA / f'{n}.npz'); F[n] = [q['a'], q['b']]; continue
    if time.time() - t0 > 220: print('PAUSE'); sys.exit(3)
    Y = make(w); X = cen(Y); F[n] = [(X[a] * X[b]).sum(1) for a, b, _, _ in dv]; np.savez(CA / f'{n}.npz', a=F[n][0], b=F[n][1]); print(n, f'{time.time() - t0:.0f}s', flush=True)
    if n == "old" and mode == "all": q = np.load(R / "teacher_default.npz"); K = cen(q["X"].astype(np.float32)); print("rebuilt old vs file, max cosine diff", max(np.abs((K[a] * K[b]).sum(1) - f).max() for (a, b, _, _), f in zip(dv, F[n])))
pt = {n: [float(rho(f, d[2])) for f, d in zip(F[n], dv)] for n in C}; bs = {n: np.array([rho(f[d[3]], d[2][d[3]]) for f, d in zip(F[n], dv)]) for n in C}
ci = lambda d: [round(float(np.percentile(d, q)), 2) for q in (2.5, 97.5)]; out = dict(n_words=len(words), pairs=[len(d[0]) for d in dv], rows={}, oob={})
for n in C: d = (bs[n] - bs["old"]).mean(0); e = (bs[n] - bs["old_nov3"]).mean(0); m = np.mean(pt[n]); r = out["rows"][n] = dict(mturk=pt[n][0], simverb=pt[n][1], dev=float(m), d_old=float(m - np.mean(pt["old"])), ci_old=ci(d), d_nov3=float(m - np.mean(pt["old_nov3"])), ci_nov3=ci(e)); print(f"{n:14s} MTurk {pt[n][0]:.1f} SimVerb {pt[n][1]:.1f} DEV {m:.2f} | vs old {r['d_old']:+.2f} {r['ci_old']} | vs old no-v3 {r['d_nov3']:+.2f} {r['ci_nov3']}")
def oob(cand, ref):
    pick = np.argmax([bs[n].mean(0) for n in cand], 0); o = np.zeros((2, 2000))
    for s, (a, b, g, I) in enumerate(dv):
        for t in range(2000): m = np.ones(len(a), bool); m[I[t]] = 0; o[s, t] = rho(F[cand[pick[t]]][s][m], g[m]) - rho(F[ref][s][m], g[m])
    d = o.mean(0); return dict(mean=float(d.mean()), ci=ci(d), mturk=float(o[0].mean()), simverb=float(o[1].mean()), picks={n: int((pick == i).sum()) for i, n in enumerate(cand)})
for fam, pre in (("main", "L"), ("nov3", "nov3_L")):
    cand = [n for n in C if n.startswith(pre) and "alone" not in n]; best = max(cand, key=lambda n: np.mean(pt[n]))
    for ref in ("old", "old_nov3") if fam == "nov3" else ("old",):
        r = oob(cand, ref); r["best"] = best; r["drop"] = [pt[best][i] - pt[ref][i] for i in (0, 1)]; r["pass"] = r["ci"][0] > 0 and min(r["drop"]) >= -1; out["oob"][f"{fam}_vs_{ref}"] = r; print(fam, "vs", ref, r)
a = max(out["rows"][f"L{l}_alone"]["dev"] for l in Q); out["alone_best"] = a; print("KILL CHECK best alone", round(a, 2), ">= 49.2:", a >= 49.2); (O / f"res_{mode}.json").write_text(json.dumps(out, indent=1))
