import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent))
import panel as Q, load, numpy as np, json, hashlib; from panel import *
D = load.dev(); K = D["key"]; x, y = D["tr"]["ctx"], D["ev"]["ctx"]; tk = np.load(OUT / "dev_train_key_SCORE_ONLY.npz"); pr = np.array([p["rank"] for p in D["pairs"]]); o = pr.ravel(); assert len(set(o.tolist())) == 200
print("manifest hashes", all(hashlib.sha256((OUT / f).read_bytes()).hexdigest() == v["sha256"] for f, v in json.loads((OUT / "manifest_dev.json").read_text())["files"].items()))
print("original words in: train windows", np.isin(x, o).sum(), "eval windows", np.isin(y, o).sum(), "candidate lists", np.isin(K["cand"], o).sum())
T = np.fromfile(S / "runs/data/tok_train.bin", np.uint16); print("train positions hold the stated word", (T[tk["pos"]] == pr[D["tr"]["pair"], tk["side"]]).all()); del T
R, art, seen, _ = reserved("dev"); print("eval positions hold the stated word", (R[K["pos"]] == K["orig"][:, 0]).all(), "| orig[:,0] agrees with side", (K["orig"][:, 0] == pr[D["ev"]["pair"], K["side"]]).all())
i = np.random.default_rng(1).choice(3200, 300, replace=False); bad = 0
for a in i:                                                                   # slow independent rebuild of 300 windows
    p = K["pos"][a]; q = []
    for step in (-1, 1):
        z_ = []; j = p + step; 
        while len(z_) < 8 and 0 <= j < len(R) and R[j] != EOR: z_.append(OOV if R[j] in o else int(R[j])); j += step
        z_ += [EOR] * (8 - len(z_)); q.append(z_[::-1] if step < 0 else z_)
    bad += q[0] + q[1] != y[a].tolist()
print("windows rebuilt independently, mismatches", bad, "of 300")
J = json.loads((S / "runs/data/split.json").read_text()); tr = J["train"]; print("DEV titles inside the 12,000 / old DEV / old TEST:", len(set(seen) & set(tr[:12000])), len(set(seen) & set(J["dev"])), len(set(seen) & set(J["test"])))
M = json.loads((W / "meaning_v2/reference_manifest.json").read_text()); hh = hashlib.sha256("\n".join(sorted(tr[12000:])).encode()).hexdigest(); print("reference.py used exactly the reserved list (same title hash):", hh == M["title_sha"], "| reserved titles", len(tr) - 12000, "DEV", sum(b100(t) < 25 for t in tr[12000:]), "TEST", sum(b100(t) >= 25 for t in tr[12000:]))
z3 = np.load(P / "experiments/w2e/corpus103/tokens.npz", allow_pickle=False); print("corpus103/tokens.npz keys", {k: z3[k].shape for k in z3.files if k in ("titles", "doc", "vocab")}, z3.files)
s5 = {tuple(r[q:q + 5]) for r in x for q in (3, 6, 9) if (r[q:q + 5] < V).all()}; print("eval rows sharing a full 5-token run (same offsets) with a train window", round(np.mean([any(tuple(r[q:q + 5]) in s5 for q in (3, 6, 9)) for r in y]), 4))
u = use_[y].sum(1); print("usable context words per eval row: median", np.median(u), "min", u.min(), "| train median", np.median(use_[x].sum(1)), "| hidden slots per eval row", K["hidden"].mean().round(2))
iw = K["in_window"]; print("candidate also present in its window: true", iw[:, :10].mean().round(4), "other", iw[:, 10:20].mean().round(4), "context-only", iw[:, 20:].mean().round(4)); lf = np.log10(cnt[K["cand"]]); print("mean log10 count: true/other", lf[:, :20].mean().round(2), "context-only", lf[:, 20:].mean().round(2))
w = words[:V].tolist(); st = lambda a, b: a[:5] == b[:5] or a.startswith(b) or b.startswith(a); rn = [[w[c] for c in NN30[k] if c not in set(o.tolist())][:10] for k in o]; print("candidates that share a stem with their original:", np.mean([st(w[k], c) for k, l in zip(o, rn) for c in l]).round(3)); ss = [any(st(w[k], w[c]) for c in r if c < V) for k, r in zip(K["orig"][:, 0], y)]; print("eval windows with a word sharing a stem with the hidden original:", np.mean(ss).round(3))
sh = np.array([p["major_share_train"] for p in D["pairs"]]); kd = np.array([p["kind"] for p in D["pairs"]]); print("major share in stored training rows: balanced", sh[kd == "balanced"].min(), sh[kd == "balanced"].max(), "skewed", sh[kd == "skewed"].min(), np.median(sh[kd == "skewed"]), sh[kd == "skewed"].max(), "| train rows per pair min", np.bincount(D["tr"]["pair"]).min(), "| eval per side min", min(min(p["n_eval"]) for p in D["pairs"]), "| natural eval occurrences, min", min(min(p["available_eval"]) for p in D["pairs"]))
pw = probe_words(); print("DEV originals also in the plan's probe:", len(set(o.tolist()) & pw), "of 200")
# solvability, teacher only (no spin model): context mean in the Google News space against candidates
g = np.stack([(idf[c] @ X[c]) for c in (r[use_[r]] for r in y)]); g = unit(g); c = X[K["cand"]]; oo = X[K["orig"]]; w0 = unit(X[pr[D["ev"]["pair"], 0]] + X[pr[D["ev"]["pair"], 1]]); e = lambda a, B: np.einsum("nd,nkd->nk", a, B); pm = np.random.default_rng(2).permutation(3200)
for nm, a in (("no context (mean of two)", w0), ("context only", g), ("context shuffled", g[pm]), ("word + .5 context", w0 + .5 * g)):
    m = load.metrics(D, e(a, c), e(a, oo)); print(f"{nm:26s}", {k: v for k, v in m.items() if "_" not in k}, "| balanced SENSE", m["SENSE_pairs"][kd == "balanced"].mean().round(3), "skewed", m["SENSE_pairs"][kd == "skewed"].mean().round(3), "| SD pair M", m["M_pairs"].std().round(3))
s2 = e(g, c); s2[iw] = np.nan; A = []
for r in s2: a, b = r[:10], r[10:20]; a, b = a[~np.isnan(a)], b[~np.isnan(b)]; A.append(((a[:, None] > b).mean()))
print("context only, SENSE without candidates that stand in the window", round(np.mean(A), 4))
NP["dev"] = 118; print("stress: 118 pairs from the DEV pool (37% of words, as TEST needs 36%):", len(choose("dev")[0]))
print([(p["words"], p["kind"], p["major_share_train"]) for p in D["pairs"][:8]])
