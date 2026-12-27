"""paired bootstrap over DEV pairs (stratified by set), seed-averaged Spearman. python ana.py "arm json" ... first is reference for differences: diff = first - other"""
import sys, json, numpy as np; from pathlib import Path; from scipy.stats import rankdata
H=Path(__file__).resolve().parent; P=H.parents[2]; sys.path.insert(0,str(P/".tmp/tracks5/plan")); import tch
rs=[json.loads(l) for l in open(H/"res.jsonl")]; G=[g for _,_,g in tch.Dv.values()]; n0=len(G[0]); r=np.random.default_rng(0); NB=5000
ix=[r.integers(0,len(g),(NB,len(g))) for g in G]; ix=[np.concatenate([np.arange(len(g))[None],i]) for g,i in zip(G,ix)]
z=lambda A:(lambda q:(q-q.mean(1,keepdims=True))/q.std(1,keepdims=True))(rankdata(A,axis=1)); gz=[z(g[i]) for g,i in zip(G,ix)]
def boot(c): c=np.array(c); return np.stack([100*(z(v[i])*g).mean(1) for v,i,g in zip((c[:n0],c[n0:]),ix,gz)])
def arm(s):
    k={a:b for a,b in json.loads(s).items() if a!="seed"} if s[0]=="{" else s
    R=[x for x in rs if (x["n"]==k if isinstance(k,str) else x["cf"] and {a:b for a,b in x["cf"].items() if a!="seed"}==k)]; R=[x for x in R if x["cf"].get("seed",0) in (1,2,3)] or R; assert R,s; return R,np.mean([boot(x["cos"]) for x in R],0)
A=[(s,*arm(s)) for s in sys.argv[1:]]; ci=lambda v:f"{v[0]:+.1f} [{np.quantile(v[1:],.025):+.1f}, {np.quantile(v[1:],.975):+.1f}]"
for s,R,b in A: print(s,f"seeds {len(R)} | {b[0,0]:.1f} / {b[1,0]:.1f} / {b.mean(0)[0]:.1f} seeds",[round(x['mean'],1) for x in R],f"rho {np.mean([x['rho'] for x in R]):.3f} r10 {np.mean([x['r10'] for x in R]):.3f} rawr10 {np.mean([x['r10_raw'] for x in R]):.3f}")
for s,R,b in A[1:]: d=A[0][2]-b; print("first -",s,"| mean",ci(d.mean(0)),"mturk",ci(d[0]),"simverb",ci(d[1]))
