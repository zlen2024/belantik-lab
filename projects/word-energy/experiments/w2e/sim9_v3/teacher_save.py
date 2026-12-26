"""Write the frozen-rule teacher to sim9_v3/runs (new files only) and print descriptive checks (DEV + vectors only)."""
import sys, json, hashlib; sys.argv = ["score.py", "all"]; src = open(__file__.replace("teacher_save.py", "teacher_score.py"), encoding="utf8").read().split("dv = []")[0]; exec(src)
from scipy.stats import spearmanr
res = json.loads((O / "res_all.json").read_text()); OUT = P / "experiments/w2e/sim9_v3/runs"; OUT.mkdir(parents=True, exist_ok=True); assert words == all_
old = np.load(R / "teacher_default.npz")["X"].astype(np.float32); K = cen(old); T = {}
for fam, fn, base in (("main_vs_old", "teacher_v3.npz", dict(gnews=1, v3=1, wide=.7)), ("nov3_vs_old", "teacher_v3_nov3.npz", dict(gnews=1, wide=.7))):
    b = res["oob"][fam]["best"]; l, w = int(b.split("_L" if "nov3" in b else "L")[1].split("_")[0]), float(b.split("_w")[1]); p = OUT / fn; assert not p.exists(), p
    Y = make(base | {l: w}); np.savez(p, words=np.array(words), X=Y.astype(np.float16)); X = cen(np.load(p)["X"].astype(np.float32)); T[fn] = X; print(fn, b, X.shape, "MB", round(p.stat().st_size / 1e6, 1), "sha256", hashlib.sha256(p.read_bytes()).hexdigest())
# descriptive: DEV split by sub-token count, and top-10 neighbour overlap with the old teacher
sys.argv = ["x", "none"]; vb = json.loads((Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen2-VL-2B-Instruct/snapshots/895c3a49bc3fa70a340399125c650a463535e71c/vocab.json").read_text(encoding="utf8")); one = np.array(["\u0120" + w in vb for w in words])
for n in ("mturk287", "simverb"):
    r = [l.split("\t") for l in (P / f"data/similarity_v4/clean/dev_{n}.tsv").read_text(encoding="utf8").splitlines()]; a, b, g = map(np.array, zip(*[(ix[a], ix[b], float(g)) for a, b, g in r if a in ix and b in ix]))
    for t, m in (("all", np.ones(len(a), bool)), ("both single-token", one[a] & one[b]), ("some multi-token", ~(one[a] & one[b]))): print(n, t, int(m.sum()), {k: round(100 * float(spearmanr((X[a] * X[b]).sum(1)[m], g[m]).statistic), 1) for k, X in dict(old=K, **T).items()})
q = np.random.default_rng(3).choice(len(words), 400, replace=False)
for fn, X in T.items():
    def top(E): s = E[q] @ E.T; s[np.arange(len(q)), q] = -9; return np.argsort(-s, 1)[:, :10]
    A, B = top(K), top(X); o = np.array([len(set(x) & set(y)) / 10 for x, y in zip(A, B)]); print(fn, "top-10 overlap with old teacher", o.mean().round(3), "single", o[one[q]].mean().round(3), "multi", o[~one[q]].mean().round(3))
    if fn == "teacher_v3.npz":
        for w in ("bank", "bishop", "walk", "purchase"): i = ix[w]; print(w, "OLD", [words[j] for j in np.argsort(-(K @ K[i]))[1:7]], "NEW", [words[j] for j in np.argsort(-(X @ X[i]))[1:7]])
