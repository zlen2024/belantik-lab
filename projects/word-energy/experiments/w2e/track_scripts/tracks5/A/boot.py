"""Paired bootstrap over DEV pairs (10,000, seed 0), best-of-grid out-of-bag check, word bootstrap, v3 exposure of DEV pairs."""
import json, sys; from pathlib import Path; import numpy as np; from scipy.stats import rankdata
O = Path("C:/Users/MuhamadDanielHakimiB/Desktop/master/projects/word-energy/.tmp/tracks5/A"); P = O.parents[2]
z = np.load(O/"scores.npz"); y = np.load(O/"scores2.npz"); nm = z["names"].tolist(); keep = [i for i, n in enumerate(y["names"].tolist()) if n not in nm]; nm += [y["names"][i] for i in keep]; S = [np.concatenate([z[f"s{j}"], y[f"s{j}"][keep]]) for j in (0, 1)]; g = [z["g0"], z["g1"]]; d = nm.index("w1/1/0.7 r300 p0.5")
def rho(S, g):
    r = rankdata(S, axis=1); h = rankdata(g); r = r-r.mean(1, keepdims=True); h = h-h.mean(); return 100*(r@h)/np.maximum(np.sqrt((r*r).sum(1)*(h@h)), 1e-12)
pt = np.stack([rho(S[j], g[j]) for j in (0, 1)], 1); BN = int(sys.argv[1]); rng = np.random.default_rng(0); bs = np.empty((BN, len(nm), 2), np.float32); oob = []; tch = [i for i, n in enumerate(nm) if not any(f"r{k} " in n for k in (96, 144, 192)) and n != "v4 fields"]
r3 = [i for i in tch if "raw" not in nm[i] and not any(f"r{k} " in nm[i] for k in (400, 500))]
for b in range(BN):
    ii = [rng.integers(0, len(x), len(x)) for x in g]; bs[b] = np.stack([rho(S[j][:, ii[j]], g[j][ii[j]]) for j in (0, 1)], 1)
    if b < 1000:
        out = [np.setdiff1d(np.arange(len(g[j])), ii[j]) for j in (0, 1)]; o = np.mean([rho(S[j][:, out[j]], g[j][out[j]]) for j in (0, 1)], 0); m = bs[b].mean(1); oob.append([o[A[np.argmax(m[A])]]-o[d] for A in (np.array(tch), np.array(r3))])
M = bs.mean(2); res = {}
def show(n, ref=d):
    i = nm.index(n); q = M[:, i]-M[:, ref]; x = [bs[:, i, j]-bs[:, ref, j] for j in (0, 1)]; dp = pt[i]-pt[ref]; lo, hi = np.percentile(q, [2.5, 97.5]); res[n+" vs "+nm[ref]] = dict(mturk=pt[i, 0], simverb=pt[i, 1], mean=pt[i].mean(), diff=dp.mean(), se=q.std(), lo=lo, hi=hi)
    print(f"{n:24s} {pt[i,0]:.1f} {pt[i,1]:.1f} {pt[i].mean():.2f} | d {dp.mean():+.2f} se {q.std():.2f} CI [{lo:+.2f},{hi:+.2f}] z {dp.mean()/max(q.std(),1e-9):+.2f} | dM {dp[0]:+.2f} ({x[0].std():.2f}) dS {dp[1]:+.2f} ({x[1].std():.2f})")
print("abs SE default", bs[:, d].std(0), M[:, d].std()); print("== vs default, sorted")
for i in np.argsort(-pt.mean(1)): show(nm[i])
print("== oob best-of-grid minus default: all, rank<=300 flattened:", np.mean(oob, 0), np.std(oob, 0))
print("== no v3 vs same setting with v3")
for t in ["raw"]+[f"r{k} p{p}" for k in (96, 144, 192, 300) for p in (.5, .75, 1)]: show("w1/0/0.7 "+t, nm.index("w1/1/0.7 "+t))
print("== PCA D steps, best p, default weights")
for a, b in ((144, 96), (192, 96), (192, 144)):
    for p in (.5, .75): show(f"w1/1/0.7 r{a} p{p}", nm.index(f"w1/1/0.7 r{b} p{p}"))
json.dump(res, open(O/"boot.json", "w"), indent=0, default=float)
sys.path.insert(0, str(P)); from word_energy.w2e import qwen_distill as Q, wikilex as W
wd = [str(x).strip().lower() for x in json.loads((P/"hf_release/word2energy-v3/vocab.json").read_text(encoding="utf8"))]; dt = W.load_stage(P/"experiments/w2e/wikilex_v1/wikilex_pairs.npz"); q, c = Q.lists(json.loads((P/"experiments/w2e/qwen_distill_v1/fit_teacher.json").read_text()), dt); K = lambda a, b: tuple(sorted((a, b)))
E = {"qwen_pos": {K(wd[a], wd[b]) for a, r in zip(q, c) for b in r[:Q.POS]}, "qwen_neg": {K(wd[a], wd[b]) for a, r in zip(q, c) for b in r[Q.POS:]}, "wikilex_pos": {K(wd[int(a)], wd[int(b)]) for a, b in dt["fit_pos"]}}; ww = np.load(P/"experiments/w2e/sim9_v1/runs/src.npz")["words"]
for j, n in ((0, "mturk"), (1, "simverb")):
    k = [K(ww[a], ww[b]) for a, b in zip(z[f"a{j}"], z[f"b{j}"])]; ex = np.array([x in E["qwen_pos"] or x in E["wikilex_pos"] for x in k]); print("exposure", n, {e: sum(x in v for x in k) for e, v in E.items()}, "either pos", ex.sum(), "| unexposed scores", {t: round(float(rho(S[j][:, ~ex], g[j][~ex])[nm.index(t)]), 1) for t in ("w1/1/0.7 r300 p0.5", "w1/0/0.7 r300 p0.5", "w1/1.5/0.7 r300 p0.5", "w1/1/0.7 r300 p0.75", "v4 fields")})
