"""Power of the nine sets from the three PUBLISHED models only (v4, Google News, local Word2Vec). No new score is printed."""
import judge9 as J, numpy as np, json, time
t0=time.time(); S0=J.bench9.sets(); words=np.load(J.SRC)["words"].tolist(); at={w:i for i,w in enumerate(words)}; need=sorted({at[x] for r in S0.values() for q in r for x in q[:2] if x in at}); M=J.baselines(words,need); ix={words[i]:k for k,i in enumerate(need)}
ok=np.all([t["known"] for ts in M.values() for t in ts],0); S={n:tuple(map(np.array,zip(*[(ix[a],ix[b],g) for a,b,g in v if a in ix and b in ix and ok[ix[a]] and ok[ix[b]]]))) for n,v in S0.items()}
pt,dr=J.evaluate(M,S,need,10000); print("bootstrap",round(time.time()-t0),"s"); v,g,w=J.BASE; o={}
w_=lambda x:np.diff(np.quantile(x,(.025,.975)))[0]
for k,n in enumerate(S):
    r=dict(n=len(S[n][0]),se_single=dr["pair"][v][:,k].std())
    for nm,b in (("w2v",w),("gn",g)):
        d=dr["pair"][v][:,k]-dr["pair"][b][:,k]; e=dr["word"][v][:,k]-dr["word"][b][:,k]; r.update({f"diff_{nm}":pt[v][n][0]-pt[b][n][0],f"ci_{nm}":np.quantile(d,(.025,.975)).round(2).tolist(),f"width_{nm}":w_(d),f"word_width_{nm}":w_(e),f"dyad_width_{nm}":3.92*J.dyad_se(M[v],M[b],*S[n]),f"p_{nm}":(d>0).mean()})
    o[n]=r; print(n,{a:(round(float(b),2) if not isinstance(b,list) else b) for a,b in r.items()},flush=True)
for nm,b in (("w2v",w),("gn",g)):
    for t in ("pair","word"): d=(dr[t][v]-dr[t][b]).mean(1); print("mean9 v4 -",nm,t,"width",round(w_(d),2),np.quantile(d,(.025,.975)).round(2))
G=np.array(list(J.GAUSS.values())); pv=np.array([pt[v][n][0] for n in S])
for nm,b in (("w2v-like",w),("gnews-like",g)):
    d=dr["pair"][b]-dr["pair"][v]; d=d-d.mean(0); print(f"equal to v4, noise {nm}: P(9/9 above v4) {(d>0).all(1).mean():.4f}, median sets won {np.median((d>0).sum(1))}, P(mean9 above) {(d.mean(1)>0).mean():.2f}", "| uniform true lead -> P(9/9)",{s:round(float((d+s>0).all(1).mean()),3) for s in (1,2,3,5,8)})
    s=dr["pair"][v]; print("   independence would give",round(.5**9,4))
l1=dr["pair"][v]-dr["pair"][w]; print("a model as good as v4 in truth (gaps = v4's observed gaps): P(9/9 above local Word2Vec)",round((l1>0).all(1).mean(),3),"| without MC",round((np.delete(l1,5,1)>0).all(1).mean(),3),"| P(9/9 above Gaussian points)",round((dr['pair'][v]>G).all(1).mean(),3),"| both",round(((l1>0)&(dr['pair'][v]>G)).all(1).mean(),3))
c=(dr["pair"][v]-dr["pair"][g]); print("v4 itself 9/9 above Google News",round((c>0).all(1).mean(),3)); json.dump(o,open(J.H/"power.json","w"),indent=1,default=float); print(round(time.time()-t0),"s")
