"""Same DEV panel as plan/probe3.py (same seed, same draws). Pseudo-word identities used to score, and to build ORACLE fields."""
import sys; from pathlib import Path; P=Path(__file__).resolve().parents[3]; W=P/"experiments/w2e"; sys.path[:0]=[str(W/"sgns_distill_v1"),str(W/"landscape_v1")]
import numpy as np, distill as d
E=np.load(W/"sgns_distill_v1/runs/final_reads_K1.25_J1.0_gnews+v3_s0.npy").astype(np.float32); E=E*(2.**-13 if abs(E).max()>50 else 1); V=5000
X,ok=d.rows("gnews+v3",V); X=d.unit(X-X[ok].mean(0))*ok[:,None]; z=np.load(W/"sgns_vocab5k_v1/runs/data/vocab.npz"); words=z["words"][:V]; cnt=z["count"][:V]
S=np.asarray(np.memmap(W/"sgns_vocab5k_v1/runs/data/tok_dev.bin",np.uint16,"r")).astype(int); idf=lambda c: np.log(cnt.sum()/cnt[c]); E0=E-E.mean(0)
sim=X@X.T; nn=np.argsort(-sim,1)[:,1:21].astype(np.int32)
def panel():
    n10=nn[:,:10]; r=np.random.default_rng(0); mid=[i for i in range(300,3000) if ok[i] and len(words[i])>3]; cN=np.bincount(S[S<V],minlength=V); cand=[i for i in mid if cN[i]>=8]; r.shuffle(cand); pairs=[]
    while len(cand)>1 and len(pairs)<150:
        a=cand.pop(); j=next((k for k in range(len(cand)-1,-1,-1) if X[a]@X[cand[k]]<.05 and not set(n10[a])&set(n10[cand[k]])),None)
        if j is None: continue
        pairs.append((a,cand.pop(j)))
    where={}; [where.setdefault(x,[]).append(i) for i,x in enumerate(S) if x<V]; rows=[]
    for a,b in pairs:
        for s,o in ((a,b),(b,a)):
            for p in r.permutation(where[s])[:4]:
                l=np.array([x for x in S[max(0,p-8):p+9] if 100<=x<V and ok[x] and x not in(s,o)])
                if len(l)<3: continue
                near=np.setdiff1d(n10[l[np.argsort(-idf(l))[:3]]].ravel(),np.r_[n10[s],n10[o],s,o]); near=r.permutation(near)[:10]
                if len(near)==10: rows.append((s,o,l,near))
    s,o=np.array([x[0] for x in rows]),np.array([x[1] for x in rows]); grp=np.minimum(s,o); perm=r.permutation(len(rows))
    for i in np.flatnonzero(grp==grp[perm]): j=next(j for j in range(len(rows)) if grp[perm[j]]!=grp[i] and grp[perm[i]]!=grp[j]); perm[i],perm[j]=perm[j],perm[i]
    return dict(pairs=pairs,s=s,o=o,ctx=[x[2] for x in rows],grp=grp,perm=perm,cand=np.stack([np.r_[n10[x[0]],n10[x[1]],x[3]] for x in rows]),isA=np.isin(s,[a for a,_ in pairs]))
def pool(T,ctx): return np.stack([(idf(l)[:,None]*T[l]).sum(0)/idf(l).sum() for l in ctx]).astype(np.float32)
def fields(p,kind):
    A=np.where(p["isA"][:,None],E[p["s"]],E[p["o"]]); B=np.where(p["isA"][:,None],E[p["o"]],E[p["s"]]); return np.where(np.arange(48)<24,A,B) if kind=="ORACLE" else (A+B)/2
def boot(x,grp,seed=0):  # mean over pairs with 95% interval
    u=np.unique(grp); m=np.array([x[grp==i].mean() for i in u]); b=m[np.random.default_rng(seed).integers(0,len(m),(2000,len(m)))].mean(1); return m.mean(),*np.percentile(b,[2.5,97.5])
