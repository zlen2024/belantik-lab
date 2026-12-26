"""One-shot judge of the nine word-similarity sets (100 x Spearman) for tables over the words of experiments/w2e/sim9_v1/runs/src.npz.

  judge9.py --repro                                   published v4, Google News and local Word2Vec numbers only (never locks)
  judge9.py --dry                                     random vectors (baselines too) through the whole path, with a throw-away lock; also checks the lock refuses a second run
  judge9.py --out result.json --arm "spin K1.25=a.npy,b.npy,c.npy" --arm "K0=..." --teacher teacher.npz [--pca 96:0.5] [--contrast "spin K1.25|K0"]

A table is .npy, or .npz with key X, one row per word in src.npz order. An all-zero row = word unknown. Each file of an arm is one seed; an arm's score is the MEAN SPEARMAN over seeds.
Arms, teacher and PCA are read as cosine after subtracting the vocabulary mean. Baselines are read exactly as published (v4 log-Bhattacharyya, the others plain cosine);
the same baselines with the mean subtracted are printed as "centred" so that nobody wins only because of the readout.
Bootstraps: pairs = Poisson(1) weights on unique word pairs shared over all sets and models (so the mean of nine respects overlap between sets);
words = product of the two words' Exponential(1) weights (conservative: about 1.7 x too wide where no word repeats); se_dyad = jackknife SE counting pairs that share a word once.
A run that scores anything new first creates judge9.lock next to this file. If it exists, the run is refused. There is no override flag."""
import argparse, hashlib, json, os, sys, tempfile, time
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

H = Path(__file__).resolve().parent
P = Path("C:/Users/MuhamadDanielHakimiB/Desktop/master/projects/word-energy")
SRC = P / "experiments/w2e/sim9_v1/runs/src.npz"; SG = P / "experiments/w2e/corpus103/word2vec300_standard/word2vec300.npz"
sys.path.insert(0, str(P / "experiments/w2e/bench9_v1")); import bench9
N9 = ("SimLex", "WordSim", "WordSim-S", "WordSim-R", "MEN", "MC", "RG", "YP", "Rel-122")
BASE = ("v4", "Google News", "Word2Vec 300 local")
PUB = {b: {n: bench9.V4[n][i] for n in N9} for i, b in enumerate(BASE)}                    # hf_release/word2energy-v4/README.md
GAUSS = dict(zip(N9, (32.23, 65.49, 76.15, 58.96, 71.31, 70.41, 77.00, 42.55, 53.74)))    # paper, best variant per set, 50D: points only
key = lambda a, b: tuple(sorted((a, b)))
sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()


# ---------- models ----------
def unit(x): return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)

def scorer(X, kind, need, centre=False):
    """rows `need` of X, ready for fast pair scores. The mean is over all known rows of X."""
    known = np.abs(X).sum(1) > 0; Y = X[need].astype(np.float64)
    if centre: Y = Y - X[known].astype(np.float64).mean(0)
    return dict(kind=kind, Y=unit(Y) if kind == "cos" else Y, known=known[need])

def pair_scores(m, i, j):
    a, b = m["Y"][i], m["Y"][j]
    if m["kind"] == "cos": return (a * b).sum(1)
    lc = lambda h: np.logaddexp(h, -h) - np.log(2.); return (lc((a + b) / 2) - (lc(a) + lc(b)) / 2).sum(1)      # log-Bhattacharyya, E = -h.s

def load_table(f, V):
    if str(f).startswith("random:"): return np.random.default_rng(int(str(f)[7:])).normal(size=(V, 96)).astype(np.float32)
    z = np.load(f); X = z if isinstance(z, np.ndarray) else z["X"]
    if X.ndim != 2 or len(X) != V: raise SystemExit(f"{f}: shape {X.shape}, need ({V}, D)")
    if not np.isfinite(X).all(): raise SystemExit(f"{f}: not finite")
    return X.astype(np.float32)

def pca(T, D, p):
    k = np.abs(T).sum(1) > 0; X = unit(T - T[k].mean(0)) * k[:, None]; X = X - X[k].mean(0) * k[:, None]; e, v = np.linalg.eigh(X.T @ X); e, v = e[::-1][:D], v[:, ::-1][:, :D]
    return (X @ v) * np.maximum(e, 1e-9) ** ((p - 1) / 2)

def baselines(words, need, centred=False):
    z = np.load(SRC); o = {}
    for n, k, kind in (("v4", "v4", "logbc"), ("Google News", "gnews", "cos")):
        X = z[k].astype(np.float32); o[n] = [scorer(X, kind, need)]
        if centred: o[n + ", centred"] = [scorer(X, "cos", need, True)]
    with np.load(SG) as s: ix = {w: i for i, w in enumerate(s["vocab"].tolist())}; r = np.array([ix.get(w, -1) for w in words]); X = s["vectors"][np.maximum(r, 0)]
    X = np.where((r >= 0)[:, None], X, 0); o[BASE[2]] = [scorer(X, "cos", need)]
    if centred: o[BASE[2] + ", centred"] = [scorer(X, "cos", need, True)]
    return o


# ---------- training exposure, same definition as scripts/audit_gaussian_comparison.py ----------
def exposure():
    f = H / "exposure.json"
    if not f.exists():
        sys.path[:0] = [str(P), str(P / "scripts")]; import audit_gaussian_comparison as A
        from word_energy.w2e import qwen_distill as Q, wikilex as W
        w = [A.norm(x) for x in json.loads((P / "hf_release/word2energy-v3/vocab.json").read_text(encoding="utf8"))]; d = W.load_stage(P / "experiments/w2e/wikilex_v1/wikilex_pairs.npz")
        q, c = Q.lists(json.loads((P / "experiments/w2e/qwen_distill_v1/fit_teacher.json").read_text()), d); B = {key(a, b) for r in bench9.sets().values() for a, b, _ in r}
        e = dict(qwen={key(w[a], w[b]) for a, r in zip(q, c) for b in r[:Q.POS]} & B, wiktionary={key(w[int(a)], w[int(b)]) for a, b in d["fit_pos"]} & B); f.write_text(json.dumps({k: sorted(v) for k, v in e.items()}))
    return {k: {tuple(x) for x in v} for k, v in json.loads(f.read_text()).items()}


# ---------- weighted Spearman, vectorised over bootstrap weights ----------
def cuts(x): s = np.sort(x); return np.argsort(x, kind="stable"), np.searchsorted(s, x, "left"), np.searchsorted(s, x, "right")

def wrank(c, W):                                                                          # W: (pairs, draws); rows are contiguous, so gathers are fast
    o, lo, hi = c; C = np.zeros((len(W) + 1, W.shape[1])); np.cumsum(W[o], 0, out=C[1:]); R = C[lo]; R += C[hi]; R /= 2; R -= np.einsum("ij,ij->j", W, R) / C[-1]; return R

def wspear(cs, cg, W):
    """100 x Spearman of each score list in cs against gold cg for every column of W: (len(cs), draws). Identical to scipy on the repeated sample."""
    G = wrank(cg, W); GW = G * W; g = np.einsum("ij,ij->j", GW, G); o = []
    for c in cs: R = wrank(c, W); o.append(100 * np.einsum("ij,ij->j", GW, R) / np.sqrt(np.maximum(g * np.einsum("ij,ij,ij->j", W, R, R), 1e-12)))
    return np.array(o)

def selftest():
    r = np.random.default_rng(0)
    for n in (30, 400):
        x, y = r.normal(size=n), r.integers(0, 9, n).astype(float); x[:5] = x[5]; W = r.poisson(1., (n, 20)).astype(float); a = wspear([cuts(x)], cuts(y), W)[0]
        for w, v in zip(W.T.astype(int), a): assert abs(v - 100 * spearmanr(np.repeat(x, w), np.repeat(y, w)).statistic) < 1e-8


# ---------- the evaluation ----------
def evaluate(models, S, need, B=10000, seed=20261226, words_boot=True):
    """models: {name: [scorer per seed]}. S: {set: (i, j, gold)} into `need`. Returns points {name: {set: [per seed]}} and draws {'pair'|'word': {name: (B, 9)}} of the seed-mean score."""
    uq = {}; pid = {n: np.array([uq.setdefault(key(int(a), int(b)), len(uq)) for a, b in zip(i, j)]) for n, (i, j, _) in S.items()}
    C = {n: (cuts(g), {m: [cuts(pair_scores(t, i, j)) for t in ts] for m, ts in models.items()}) for n, (i, j, g) in S.items()}
    pt = {m: {n: wspear(C[n][1][m], C[n][0], np.ones((len(S[n][0]), 1)))[:, 0].tolist() for n in S} for m in models}; dr = {}
    for t in ("pair", "word")[:1 + words_boot]:
        r = np.random.default_rng([seed, t == "word"]); dr[t] = {m: np.zeros((B, len(S))) for m in models}
        for o in range(0, B, 250):
            b = min(250, B - o); W0 = r.poisson(1., (len(uq), b)).astype(float) if t == "pair" else r.exponential(1., (len(need), b))
            for k, n in enumerate(S):
                W = W0[pid[n]] if t == "pair" else W0[S[n][0]] * W0[S[n][1]]
                for m in models: dr[t][m][o:o + b, k] = wspear(C[n][1][m], C[n][0], W).mean(0)
    return pt, dr

def influence(models, S):
    """leave-one-pair-out change of the seed-mean score: {model: {set: vector}}"""
    o = {m: {} for m in models}
    for n, (i, j, g) in S.items():
        N = len(g); cg = cuts(g); C = {m: [cuts(pair_scores(t, i, j)) for t in ts] for m, ts in models.items()}; D = {m: np.zeros(N) for m in models}
        for a in range(0, N, 250):
            k = min(250, N - a); W = np.ones((N, k)); W[a + np.arange(k), np.arange(k)] = 0
            for m in models: D[m][a:a + k] = wspear(C[m], cg, W).mean(0)
        for m in models: o[m][n] = D[m] - D[m].mean()
    return o

def dyad_se(d, i, j):
    """SE from influences d; two pairs are correlated if they share a word"""
    q = max(i.max(), j.max()) + 1; node = np.bincount(i, d, q) + np.bincount(j, d, q); same = {}
    for x, y, v in zip(i, j, d): same[key(int(x), int(y))] = same.get(key(int(x), int(y)), 0) + v
    return float(np.sqrt(max((node ** 2).sum() - sum(v * v for v in same.values()), 0)))           # the pair itself was counted twice

ci = lambda x: [round(float(v), 2) for v in np.nanquantile(x, (.025, .975))]
def verdict(p, c): return "win" if p > 0 and c[0] > 0 else "loss" if p < 0 and c[1] < 0 else "tie" + ("+" if p > 0 else "-")

def judge(models, S0, words, need, new, contrasts, B):
    """S0: {set: rows (a, b, gold)}. Keeps the pairs every model knows."""
    ix = {w: k for k, w in enumerate(words[i] for i in need)}; ok = np.all([t["known"] for ts in models.values() for t in ts], 0); known = {w for w, k in ix.items() if ok[k]}; ex = exposure(); base = int(np.load(SRC)["base"]); freq = set(words[:base])
    arr = lambda r: tuple(map(np.array, zip(*[(ix[a], ix[b], g) for a, b, g in r]))); mean = lambda d: float(np.mean(list(d.values())))
    full = {n: [r for r in v if r[0] in known and r[1] in known] for n, v in S0.items()}
    subs = {"all": full, "no Qwen pairs": {n: [r for r in v if key(*r[:2]) not in ex["qwen"]] for n, v in full.items()}, "no Qwen or Wiktionary pairs": {n: [r for r in v if key(*r[:2]) not in ex["qwen"] | ex["wiktionary"]] for n, v in full.items()}, "only frequent 30k words": {n: [r for r in v if r[0] in freq and r[1] in freq] for n, v in full.items()}}
    out = {"counts": {n: dict(file=len(S0[n]), in_table=sum(a in ix and b in ix for a, b, _ in S0[n]), **{s: len(v[n]) for s, v in subs.items()}) for n in S0}}
    for s, sets in subs.items():
        S = {n: arr(r) for n, r in sets.items()}; pt, dr = evaluate(models, S, need, B if s == "all" else B // 5, words_boot=s == "all"); inf = influence({k: models[k] for k in {*new, *BASE}}, S) if s == "all" else None; m = {k: {n: float(np.mean(v)) for n, v in d.items()} for k, d in pt.items()}; o = out[s] = dict(per_seed=pt, mean={k: dict(v, mean9=mean(v)) for k, v in m.items()}, ci_pair={k: dict(zip([*S, "mean9"], [*map(ci, v.T), ci(v.mean(1))])) for k, v in dr["pair"].items()}, versus={})
        for a in new:
            for b in [x for x in models if x != a]:
                dp = dr["pair"][a] - dr["pair"][b]; q = o["versus"].setdefault(a, {})[b] = {}
                for k, n in enumerate([*S, "mean9"]):
                    x = m[a][n] - m[b][n] if n in S else mean(m[a]) - mean(m[b]); c = ci(dp[:, k] if n in S else dp.mean(1)); q[n] = dict(diff=round(x, 2), ci_pair=c, verdict=verdict(x, c))
                    if s == "all":
                        dw = dr["word"][a] - dr["word"][b]; q[n]["ci_word"] = ci(dw[:, k] if n in S else dw.mean(1))
                        if n in S and b in BASE: se = q[n]["se_dyad"] = round(dyad_se(inf[a][n] - inf[b][n], *S[n][:2]), 2); q[n]["robust"] = q[n]["verdict"] if abs(x) > 1.96 * se else "tie" + ("+" if x > 0 else "-")
                q["points"] = f"{sum(q[n]['diff'] > 0 for n in S)}/9 higher, {sum(q[n]['verdict'] == 'win' for n in S)} win, {sum(q[n]['verdict'] == 'loss' for n in S)} loss" + (f", {sum(q[n]['robust'] == 'win' for n in S)} win also when pairs that share a word are correlated" if s == "all" and b in BASE else "")
            q = o["versus"][a]["Gaussian (paper points)"] = {n: round(m[a][n] - GAUSS[n], 2) for n in S}; q["points"] = f"{sum(v > 0 for v in q.values())}/9 higher; no pairing possible"
        if s == "all":
            o["contrasts"] = {}
            for a, b in contrasts:
                x, y = dr["pair"][a].mean(1), dr["pair"][b].mean(1); sa, sb = (np.mean([pt[k][n] for n in S], 0) for k in (a, b))
                o["contrasts"][f"{a} | {b}"] = dict(diff=round(mean(m[a]) - mean(m[b]), 2), ci_pair=ci(x - y), ci_word=ci(dr["word"][a].mean(1) - dr["word"][b].mean(1)), ratio=round(mean(m[a]) / mean(m[b]), 4) if abs(mean(m[b])) > 5 else None, ratio_ci=ci(x / y) if abs(mean(m[b])) > 5 else None, seeds_a=np.round(sa, 2).tolist(), seeds_b=np.round(sb, 2).tolist(), lowest_a_above_highest_b=bool(min(sa) > max(sb)))
    return out

def show(o, new):
    print("pairs", {n: tuple(c.values()) for n, c in o["counts"].items()}, "= file, in table, then subsets")
    for s in [k for k in o if k not in ("counts", "record")]:
        print(f"\n[{s}]", *N9, "mean", sep=" | "); [print(f"{k:34s}", *(f"{x:6.2f}" for x in v.values())) for k, v in o[s]["mean"].items()]
        if s == "all": print(f"{'Gaussian (paper)':34s}", *(f"{x:6.2f}" for x in GAUSS.values()), f"{np.mean(list(GAUSS.values())):6.2f}")
        for a in new:
            for b in (*BASE, "Gaussian (paper points)"): print(f"  {a} vs {b}: {o[s]['versus'][a][b]['points']}", "" if "mean9" not in o[s]["versus"][a][b] else o[s]["versus"][a][b]["mean9"])
    for k, v in o["all"]["contrasts"].items(): print("contrast", k, v)


def run(a, lock, S0, dry=False):
    words = np.load(SRC)["words"].tolist(); V = len(words); at = {w: i for i, w in enumerate(words)}; need = sorted({at[x] for r in S0.values() for q in r for x in q[:2] if x in at}); arms = {}
    for s in a.arm: n, f = s.split("=", 1); arms[n.strip()] = [x.strip() for x in f.split(",")]
    files = {**arms, **({"teacher": [a.teacher]} if a.teacher else {})}; contrasts = [tuple(x.strip() for x in c.split("|")) for c in a.contrast]
    if not files: raise SystemExit("nothing to score")
    if any(f.startswith(BASE) for f in files): raise SystemExit("arm name clashes with a baseline")
    if Path(a.out).exists(): raise SystemExit(f"refusing to overwrite {a.out}")
    if lock.exists(): raise SystemExit(f"REFUSED: {lock} exists, the nine sets were already opened:\n{lock.read_text()[:600]}")
    # everything that can fail is checked before the lock is written
    selftest(); exposure(); models = baselines(words, need, True); old = set(models)
    if dry:                                                                              # nothing real is scored in a dry run, baselines included
        for k, ts in enumerate(models.values()): ts[0].update(kind="cos", Y=unit(np.random.default_rng(100 + k).normal(size=(len(need), 96))))
    for n, fs in files.items(): models[n] = [scorer(load_table(f, V), "cos", need, True) for f in fs]
    for p in a.pca if a.teacher else []: D, q = p.split(":"); models[f"PCA-{D} p{q} of teacher"] = [scorer(pca(load_table(a.teacher, V), int(D), float(q)), "cos", need, True)]
    new = [m for m in models if m not in old]
    for c in contrasts:
        if len(c) != 2 or not set(c) <= set(models): raise SystemExit(f"unknown contrast {c}; have {list(models)}")
    rec = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), dry=dry, out=str(a.out), judge_sha256=sha(__file__), src_sha256=sha(SRC), files={n: {f: None if f.startswith("random:") else sha(f) for f in fs} for n, fs in files.items()}, pca=a.pca, contrasts=a.contrast, bootstrap=a.B)
    with open(lock, "x") as f: json.dump(rec, f, indent=1)                       # atomic: fails if somebody else got here first
    o = judge(models, S0, words, need, new, contrasts, a.B); o["record"] = rec; Path(a.out).write_text(json.dumps(o, indent=1)); show(o, new); return o

def repro(S0):
    selftest(); words = np.load(SRC)["words"].tolist(); at = {w: i for i, w in enumerate(words)}; need = sorted({at[x] for r in S0.values() for q in r for x in q[:2] if x in at}); M = baselines(words, need); ix = {words[i]: k for k, i in enumerate(need)}; worst = 0
    ok = np.all([t["known"] for ts in M.values() for t in ts], 0)
    for n, v in S0.items():
        r = [(ix[a], ix[b], g) for a, b, g in v if a in ix and b in ix and ok[ix[a]] and ok[ix[b]]]; i, j, g = map(np.array, zip(*r)); s = {m: 100 * spearmanr(pair_scores(ts[0], i, j), g).statistic for m, ts in M.items()}; d = {m: s[m] - PUB[m][n] for m in s}; worst = max(worst, *map(abs, d.values()))
        print(f"{n:10s} pairs {len(v)} used {len(r)}", *(f"{m} {s[m]:.3f} (published {PUB[m][n]:.2f}, {d[m]:+.3f})" for m in s), sep=" | ")
    print(f"largest difference {worst:.3f}:", "PASS" if worst <= .05 else "FAIL"); return worst <= .05

if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--repro", action="store_true"); p.add_argument("--dry", action="store_true"); p.add_argument("--arm", action="append", default=[]); p.add_argument("--teacher"); p.add_argument("--pca", action="append", default=[]); p.add_argument("--contrast", action="append", default=[]); p.add_argument("--out"); p.add_argument("--B", type=int, default=10000); a = p.parse_args(); S0 = bench9.sets(); assert tuple(S0) == N9
    if a.repro: sys.exit(0 if repro(S0) else 1)
    if a.dry:
        t = Path(tempfile.mkdtemp(dir=H, prefix="dry_")); a.arm = ["random A=random:0,random:1,random:2", "random B=random:3,random:4,random:5"]; a.teacher = "random:9"; a.pca = ["48:0.5"]; a.contrast = ["random A|random B"]; a.out = t / "result.json"; t0 = time.time()
        try:
            run(a, t / "judge9.lock", S0, True); print(f"dry run {time.time() - t0:.0f} s"); a.out = t / "second.json"
            try: run(a, t / "judge9.lock", S0, True)
            except SystemExit as e: print("second run:", str(e).splitlines()[0][:60], "... OK")
            else: raise AssertionError("the lock did not refuse")
        finally: [f.unlink() for f in t.iterdir()]; t.rmdir()
        sys.exit()
    if not a.out: p.error("--out is needed")
    run(a, H / "judge9.lock", S0)
