"""The nine word-similarity sets used for Word2Energy v4 (100 x Spearman). All were seen before in this project: exploratory, never use them to choose a setting.
sets() -> {name: (a, b, gold)}; score(words, X, centre) -> {name: (rho, pairs used)}; pairs with an unknown word are dropped, and the count is reported."""
import csv, json, sys, zipfile; from pathlib import Path; import numpy as np; from scipy.stats import spearmanr
H = Path(__file__).resolve().parent; P = H.parents[2]; D = P / "experiments/gaussian_benchmark/data"
V4 = dict(zip(("SimLex", "WordSim", "WordSim-S", "WordSim-R", "MEN", "MC", "RG", "YP", "Rel-122"), zip((43.20, 72.76, 79.98, 66.15, 78.03, 78.89, 78.37, 55.52, 68.79), (44.06, 69.47, 77.61, 62.49, 76.24, 78.80, 76.01, 56.95, 68.88), (36.28, 69.35, 75.97, 62.42, 70.89, 78.65, 73.53, 46.83, 59.61))))   # v4, Google News cosine, local Word2Vec 300
def sets():
    def tx(f, sep=None): return [(v[0].strip().lower(), v[1].strip().lower(), float(v[2])) for v in (l.strip().split(sep) for l in f.read_text(encoding="utf-8-sig").splitlines() if l.strip() and l[0] != "#")]
    js = lambda n: [(str(x["term1"]).strip().lower(), str(x["term2"]).strip().lower(), float(x["value"])) for x in json.loads((D / n).read_text(encoding="utf8"))]
    with zipfile.ZipFile(D / "SimLex-999.zip") as z: sl = [(r["word1"].lower(), r["word2"].lower(), float(r["SimLex999"])) for r in csv.DictReader(z.read("SimLex-999/SimLex-999.txt").decode("utf-8-sig").splitlines(), delimiter="\t")]
    return {"SimLex": sl, "WordSim": tx(P / "experiments/wordsim353_source.tsv"), "WordSim-S": tx(D / "wordsim_similarity.txt"), "WordSim-R": tx(D / "wordsim_relatedness.txt"), "MEN": js("men3000.json"), "MC": js("mc30.json"), "RG": tx(D / "RG65.txt", ";"), "YP": js("yp130.json"), "Rel-122": js("rel122.json")}
unit = lambda x: x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)
def score(words, X, centre=True, known=None, S=None):
    known = np.ones(len(X), bool) if known is None else known; X = unit(X.astype(np.float64) - (X[known].mean(0) if centre else 0)); ix = {w: i for i, w in enumerate(words) if known[i]}; o = {}
    for n, r in (S or sets()).items(): q = [(ix[a], ix[b], g) for a, b, g in r if a in ix and b in ix]; a, b, g = map(np.array, zip(*q)); o[n] = (round(100 * float(spearmanr((X[a] * X[b]).sum(1), g).statistic), 2), len(q))
    return o
if __name__ == "__main__":
    sys.argv = ["x"]; sys.path.insert(0, str(H.parent / "sgns_distill_v1")); import distill as d, refs, arms
    R = d.H / "runs"; z = np.load(R / "teacher.npz"); w = z["words"].tolist(); S = sets(); T, ok = d.rows("gnews+v3", 5000); L = lambda c: d.fields(np.load(R / f"{arms.name(c)}.npy"), c); ix = {a: i for i, a in enumerate(w)}
    sg = np.load(P / "experiments/w2e/corpus103/word2vec300_standard/word2vec300.npz"); si = {a: i for i, a in enumerate(sg["vocab"].tolist())}
    E = {"spin THRML, D48": [L(c) for c in arms.SAMPLED[:3]], "PCA-48 teacher": [refs.pca(T.astype(np.float32), 48, .5)], "teacher": [T.astype(np.float32)], "Word2Vec D48, teacher pairs": [L(c) for c in arms.EXACT[3::5]]}; o = {}
    k5 = {n: [r for r in v if ix.get(r[0], 9e9) < 5000 and ix.get(r[1], 9e9) < 5000 and ok[ix[r[0]]] and ok[ix[r[1]]] and r[0] in si and r[1] in si] for n, v in S.items()}
    for n, es in E.items(): o[n] = {k: round(float(np.mean([score(w[:5000], e, True, ok, k5)[k][0] for e in es])), 2) for k in S}
    u = sorted({x for r in k5.values() for q in r for x in q[:2]}); o["local Word2Vec 300, same pairs"] = {k: v[0] for k, v in score(u, sg["vectors"][[si[x] for x in u]], False, None, k5).items()}
    cov = {n: dict(pairs=len(v), V5000=len(k5[n]), V30000=sum(a in ix and b in ix for a, b, _ in v)) for n, v in S.items()}; (H / "start.json").write_text(json.dumps(dict(coverage=cov, same_pairs_V5000=o), indent=1))
    print("cov", {n: tuple(c.values()) for n, c in cov.items()}); [print(f"{n:32s}", *v.values(), "| mean", round(np.mean(list(v.values())), 2)) for n, v in o.items()]
    A = {x for r in S.values() for q in r for x in q[:2]}; print("benchmark words", len(A), "missing from 30k", len([a for a in A if a not in ix]))
