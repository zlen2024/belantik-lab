"""DEV only (MTurk-287, SimVerb-dev): standard errors, and what centring and spectrum flattening do to the BASELINES."""
import judge9 as J, numpy as np
P=J.P; z=np.load(J.SRC); words=z["words"].tolist(); at={w:i for i,w in enumerate(words)}
with np.load(J.SG) as s: ix={w:i for i,w in enumerate(s["vocab"].tolist())}; r=np.array([ix.get(w,-1) for w in words]); X=s["vectors"][np.maximum(r,0)]; X=np.where((r>=0)[:,None],X,0).astype(np.float32)
D={}
for n in ("mturk287","simverb"):
    q=[l.split("\t") for l in (P/f"data/similarity_v4/clean/dev_{n}.tsv").read_text(encoding="utf8").splitlines()]; q=[(at[a],at[b],float(g)) for a,b,g in q if a in at and b in at and r[at[a]]>=0 and r[at[b]]>=0]; D[n]=tuple(map(np.array,zip(*q)))
print({n:len(v[0]) for n,v in D.items()}); need=np.arange(len(words)); v4=z["v4"].astype(np.float32); g=z["gnews"].astype(np.float32); T=np.load(P/"experiments/w2e/sim9_v1/runs/teacher_default.npz")["X"].astype(np.float32)
def fl(X,k,p): return J.pca(X,k,p)
M={"v4 logBC":[J.scorer(v4,"logbc",need)],"v4 centred":[J.scorer(v4,"cos",need,True)],"v4 flat300 p.5":[J.scorer(fl(v4,300,.5),"cos",need,True)],"gnews raw":[J.scorer(g,"cos",need)],"gnews centred":[J.scorer(g,"cos",need,True)],"gnews flat300 p.5":[J.scorer(fl(g,300,.5),"cos",need,True)],"w2v raw":[J.scorer(X,"cos",need)],"w2v centred":[J.scorer(X,"cos",need,True)],"w2v flat300 p.5":[J.scorer(fl(X,300,.5),"cos",need,True)],"teacher":[J.scorer(T,"cos",need,True)],"PCA-96 p.5":[J.scorer(fl(T,96,.5),"cos",need,True)],"PCA-96 p1":[J.scorer(fl(T,96,1.),"cos",need,True)]}
pt,dr=J.evaluate(M,D,need,4000,words_boot=False); d=dr["pair"]
for m in M: x=[pt[m][n][0] for n in D]; e=d[m].mean(1)-d["v4 logBC"].mean(1); print(f"{m:20s} mturk {x[0]:.1f} (se {d[m][:,0].std():.1f}) simverb {x[1]:.1f} (se {d[m][:,1].std():.1f}) mean {np.mean(x):.1f} (se {d[m].mean(1).std():.1f}) | minus v4 {np.mean(x)-np.mean([pt['v4 logBC'][n][0] for n in D]):+.1f} (paired se {e.std():.1f})")
