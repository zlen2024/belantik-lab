"""One-shot judge of final_simverb, final_mturk771, final_rw (100 x Spearman, mean of 3 seeds, cosine of centred rows). Functions from sim9_v2/judge9.py.
  judge.py --dry    random vectors AND random gold through the whole path     judge.py --open    writes judge.lock first; a second run is refused"""
import sys, json, time, hashlib; from pathlib import Path; H = Path(__file__).resolve().parent; sys.path[:0] = [str(H), str(H.parent / "sim9_v2")]
import numpy as np, judge9 as J; from pairs import F; P = H.parents[2]; R1 = H.parent / "sim9_v1/runs"; O = H / "runs"; TEACH = H.parent / "sim9_v3/runs/teacher_v3.npz"
A = {"spin THRML": [R1 / f"fin_K0.0_J1.0_D96_p56M_s{s}.npy" for s in (1, 2, 3)], "same, exact formula": [O / f"lut_s{s}.npy" for s in (1, 2, 3)], "chain, exact formula": [O / f"spin_s{s}.npy" for s in (1, 2, 3)], "Word2Vec same pairs": [O / f"w2vlr35_s{s}.npy" for s in (1, 2, 3)]}
G, W, N = "Google News, centred", "Word2Vec same pairs", "spin THRML"; dry = "--dry" in sys.argv; assert dry or "--open" in sys.argv
def main():
    lock, out = H / "judge.lock", H / "result.json"; assert dry or not (lock.exists() or out.exists()), "REFUSED: already opened"
    if not dry: assert json.loads((H / "result_dev.json").read_text())["entry"], "entry gate failed"
    J.selftest(); z = np.load(J.SRC); words = z["words"].tolist(); ix = {w: i for i, w in enumerate(words)}; r = np.random.default_rng(0); rows = {n: [l.split("\t") for l in (P / f"data/similarity_v4/clean/final_{n}.tsv").read_text(encoding="utf8").splitlines()] for n in F}
    need = np.array(sorted({ix[x] for v in rows.values() for q in v for x in q[:2] if x in ix})); V = len(words); T = np.load(TEACH)["X"].astype(np.float32); sc = lambda X, c=True: J.scorer(X.astype(np.float32), "cos", need, c); M = {k: v for k, v in J.baselines(words, need, True).items() if not k.startswith("v4")}
    if dry: M = {k: [sc(r.normal(size=(V, 96)))] for k in M}
    for k, fs in A.items(): M[k] = [sc(r.normal(size=(V, 96)) if dry else J.load_table(f, V)) for f in fs]
    for k, X in (("teacher", lambda: T), ("PCA-96 p1 of teacher", lambda: J.pca(T, 96, 1.)), ("PCA-96 p1.5 of teacher", lambda: J.pca(T, 96, 1.5))): M[k] = [sc(r.normal(size=(V, 96)) if dry else X())]
    cover = {n: dict(file=len(v), in_table=sum(q[0] in ix and q[1] in ix for q in v)) for n, v in rows.items()}; kn = np.all([t["known"] for ts in M.values() for t in ts], 0); ok = {int(need[i]) for i in np.flatnonzero(kn)}; pos = {int(v): i for i, v in enumerate(need)}
    rec = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), dry=dry, judge=J.sha(__file__), judge9=J.sha(J.__file__), teacher=J.sha(TEACH), files={} if dry else {k: [J.sha(f) for f in v] for k, v in A.items()})
    if not dry:
        with open(lock, "x") as f: json.dump(rec, f, indent=1)
    S = {}
    for n, v in rows.items(): q = [(pos[ix[a]], pos[ix[b]], r.random() if dry else float(g)) for a, b, g in v if ix.get(a, -1) in ok and ix.get(b, -1) in ok]; S[n] = tuple(map(np.array, zip(*q))); cover[n]["scored"] = len(q)
    pt, dr = J.evaluate(M, S, need, 500 if dry else 10000, seed=20261227); mean = {k: {**{n: round(float(np.mean(v)), 2) for n, v in d.items()}, "mean3": round(float(np.mean([np.mean(v) for v in d.values()])), 2)} for k, d in pt.items()}; vs = {}
    for b in M:
        if b == N: continue
        vs[b] = {}
        for k, n in enumerate([*S, "mean3"]): f = lambda t: (dr[t][N] - dr[t][b])[:, k] if n in S else (dr[t][N] - dr[t][b]).mean(1); x = float(np.mean(pt[N][n]) - np.mean(pt[b][n])) if n in S else float(np.mean([np.mean(pt[N][m]) - np.mean(pt[b][m]) for m in S])); c = J.ci(f("pair")); vs[b][n] = dict(diff=round(x, 2), ci_pair=c, ci_word=J.ci(f("word")), verdict=J.verdict(x, c))
    g, w = vs[G]["mean3"], vs[W]["mean3"]; o = dict(cover=cover, mean=mean, per_seed=pt, versus=vs, F1_beats_google_news=bool(g["ci_pair"][0] > 0), F2_vs_word2vec_same_pairs="win" if w["ci_pair"][0] > 0 else "not worse" if w["ci_pair"][0] > -1 else "loss" if w["ci_pair"][1] < 0 else "undetermined", record=rec)
    if not dry: out.write_text(json.dumps(o, indent=1))
    print(cover); [print(f"{k:28s}", *v.values()) for k, v in mean.items()]; [print("vs", b, v) for b, v in vs.items()]; print(o["F1_beats_google_news"], o["F2_vs_word2vec_same_pairs"])
main()
