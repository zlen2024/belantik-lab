"""paired bootstrap over DEV pairs (4,000 draws). groups = mean Spearman over seeds of each config; python boot.py"""
import json, numpy as np; from pathlib import Path; from scipy.stats import rankdata
O = Path(__file__).resolve().parent; P = O.parents[2]; w = set(np.load(P/"experiments/w2e/sim9_v1/runs/teacher_default.npz")["words"].tolist()); G = []
for n in ("mturk287","simverb"): q = [l.split("\t") for l in (P/f"data/similarity_v4/clean/dev_{n}.tsv").read_text(encoding="utf8").splitlines()]; G.append(np.array([float(g) for a,b,g in q if a in w and b in w]))
n0 = len(G[0]); r = np.random.default_rng(0); I = [r.integers(0, len(g), (4000, len(g))) for g in G]
def cor(a, b): a = a-a.mean(1, keepdims=True); b = b-b.mean(1, keepdims=True); return 100*(a*b).sum(1)/np.sqrt((a*a).sum(1)*(b*b).sum(1))
RG = [rankdata(g[i], axis=1) for g,i in zip(G,I)]; pt = lambda c: np.mean([cor(rankdata(x)[None], rankdata(g)[None])[0] for x,g in zip((c[:n0],c[n0:]),G)])
bs = lambda c: np.mean([cor(rankdata(x[i], axis=1), rg) for x,i,rg in zip((c[:n0],c[n0:]),I,RG)], 0)
L = lambda n: np.load(O/f"dc_{n}.npy"); B = {k: (pt(L(k)), bs(L(k))) for k in ("v4_cosine","v4_centred","teacher")}; S = {}
for l in (O/"res.jsonl").read_text().splitlines():
    o = json.loads(l); c = o["cf"]; k = json.dumps({x: c.get(x) for x in ("arm","V","D","ppw","K","lr","k","half","tau","noban") if c.get(x) is not None}); S.setdefault(k, []).append(o)
M = {}
for k,v in S.items():
    b = np.mean([bs(L(o["id"])) for o in v], 0); m = np.mean([o["mean"] for o in v]); M[k] = (m, b); t = " | ".join(f"- {n} {m-B[n][0]:+.1f} [{np.quantile(b-B[n][1],.025):+.1f},{np.quantile(b-B[n][1],.975):+.1f}]" for n in ("v4_cosine","teacher"))
    print(k, f"seeds {sorted(o['cf']['seed'] for o in v)} mturk {np.mean([o['mturk'] for o in v]):.1f} simverb {np.mean([o['simverb'] for o in v]):.1f} mean {m:.2f} (" + " ".join(f"{o['mean']:.1f}" for o in v) + f") SE {b.std():.1f} core rho {np.mean([o['core_rho'] for o in v]):.3f} r10 {np.mean([o['core_r10'] for o in v]):.3f} all rho {np.mean([o['all_rho'] for o in v]):.3f} r10 {np.mean([o['all_r10'] for o in v]):.3f} | {t}")
key = lambda a: json.loads(a); print("\nmore pairs, same config:")
for a in M:
    for b in M:
        x, y = key(a), key(b)
        if x["ppw"] == 470 and y["ppw"] == 930 and {**x,"ppw":0} == {**y,"ppw":0} and len(S[a]) == len(S[b]): e = M[b][1]-M[a][1]; print(x["V"], x["D"], x["arm"], x["K"], f"930 - 470: {M[b][0]-M[a][0]:+.2f} [{np.quantile(e,.025):+.1f},{np.quantile(e,.975):+.1f}]")
print("\nextra:"); g = lambda **q: next(M[k] for k in M if all(key(k).get(a) == b for a,b in {"arm":"hostavg","K":1.25,"noban":None,**q}.items()))
def dif(n, a, b): e = a[1]-b[1]; print(f"{n}: {a[0]-b[0]:+.2f} [{np.quantile(e,.025):+.1f},{np.quantile(e,.975):+.1f}]")
A = g(V=30168,D=96,ppw=930,lr=.4); F = g(V=30168,D=96,ppw=470,lr=.8); dif("30k 930 lr .4 - v4 centred", A, B["v4_centred"]); dif("30k 470 lr .8 - v4 centred", F, B["v4_centred"]); dif("30k 930 lr .4 - 470 lr .8", A, F)
dif("30k - 5k at 930", A, g(V=5000,D=96,ppw=930,lr=.4)); dif("30k D96 - D48 at 930", A, g(V=30168,D=48,ppw=930,lr=.4)); dif("30k 470 - 230 D96", g(V=30168,D=96,ppw=470,lr=.4), g(V=30168,D=96,ppw=230,lr=.4))
for n,q in (("surr -17",dict(arm="surr")),("w2v",dict(arm="w2v")),("K 0",dict(K=0))):
    try: X = g(V=30168,D=96,ppw=470,**q); dif("30k 470 lr .8 pooled - "+n, F, X); dif(n+" - v4 cosine", X, B["v4_cosine"])
    except StopIteration: print("missing", n)
