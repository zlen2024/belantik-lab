import sys, json, csv; from pathlib import Path; import numpy as np; from safetensors import safe_open
P = Path("C:/Users/MuhamadDanielHakimiB/Desktop/master/projects/word-energy"); O = P/".tmp/tracks5/plan"
sys.path.insert(0, str(P/"experiments/w2e/bench9_v1"))
w4 = json.loads((P/"hf_release/word2energy-v4/vocab.json").read_text(encoding="utf8")); big = {x:i for i,x in enumerate(w4)}
w30 = np.load(P/"experiments/w2e/sgns_vocab5k_v1/runs/data/vocab.npz")["words"].tolist(); print("vocab.npz", len(w30), "v4", len(w4), w30[:5], w4[:5])
rank = {x:i for i,x in enumerate(w30)}
import bench9
B = {x for r in bench9.sets().values() for q in r for x in q[:2]}
D = {}
for n in ("dev_mturk287","dev_simverb"): D[n] = [l.split("\t") for l in (P/f"data/similarity_v4/clean/{n}.tsv").read_text(encoding="utf8").splitlines()]
dw = {x for v in D.values() for q in v for x in q[:2]}
print("bench words", len(B), "in v4", sum(x in big for x in B), "dev words", len(dw), "in v4", sum(x in big for x in dw))
S = bench9.sets()
for N in (5000,10000,20000,30000,40000,50000,75000,100000,149459):   # coverage only, no scores
    print(N, "words", sum(rank.get(x,1e9)<N for x in B), "dev", sum(rank.get(x,1e9)<N for x in dw), {n: sum(rank.get(a,1e9)<N and rank.get(b,1e9)<N for a,b,_ in v) for n,v in S.items()})
print("not in v4", [x for x in B if x not in big])
w = [x for x in w30[:4500] if x in big]; s = set(w); w += sorted(x for x in dw if x in big and x not in s); ix = np.array([big[x] for x in w]); print("probe vocab", len(w))
def st(f, cut):
    with safe_open(f, "np") as t:
        k = [q for q in t.keys() if "field" in q][0]; sl = t.get_slice(k); n = sl.get_shape(); print(f, k, n); o = np.zeros((len(ix), min(cut, n[1])), np.float16)
        for a in range(0, n[0], 20000): m = (ix>=a)&(ix<a+20000); o[m] = sl[a:min(a+20000,n[0])][ix[m]-a][:, :cut]
    return o
v3 = st(P/"hf_release/word2energy-v3/model.safetensors", 768); wide = st(P/"hf_release/word2energy-v2/model-wide.safetensors", 900); v4 = st(P/"hf_release/word2energy-v4/model.safetensors", 900)
z = np.load(P/"experiments/w2e/v5_gnews/gnews_rows.npz"); g = z["vectors"]; g = g[ix].astype(np.float16); gf = z["found"][ix]
z = np.load(P/"experiments/w2e/corpus103/word2vec300_standard/word2vec300.npz"); sv = {x:i for i,x in enumerate(z["vocab"].tolist())}; si = np.array([sv.get(x,-1) for x in w]); q = z["vectors"][np.maximum(si,0)].astype(np.float16)
np.savez(O/"T.npz", words=np.array(w), v3=v3, wide=wide, v4=v4, gnews=g, gnews_ok=gf, sgns300=q, sgns300_ok=si>=0); print((O/"T.npz").stat().st_size>>20, "MB")
