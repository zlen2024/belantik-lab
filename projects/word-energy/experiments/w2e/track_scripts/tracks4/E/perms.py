"""Many shuffles (permutation noise) and the strict SWITCH test: both sentences of a pair right. ORACLE and average fields. Hub engaged valley: 20 shuffles; word-graph lowest valley: 3."""
import sys; from pathlib import Path; sys.path.insert(0,str(Path(__file__).parent)); from valley import *; from panel import *; import time; t0=time.time()
p=panel(); n=len(p["s"]); g0=3*pool(E,p["ctx"]).astype(float); un=lambda x:x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-9); CE=un(E0[p["cand"]]); mu=E.mean(0); Y=starts(64,32); bad=np.flatnonzero(~ok); grp=p["grp"]; isA=p["isA"]
def switch(c):  # c: 0 true, 1 other, 2 ctx
    o=[(c[(grp==u)&isA]==0).mean()*(c[(grp==u)&~isA]==0).mean() for u in np.unique(grp) if ((grp==u)&isA).any() and ((grp==u)&~isA).any()]; return np.mean(o)
def hub(h,g):
    u=u_of(h,g,np.zeros((n,16)),1.25); y=descend_hub(u,Y,1.25); U=np.where((y[...,1::2]>0).any(-1),U_hub(u[:,None],y,1.25),1e9); on=np.repeat(y[np.arange(n),U.argmin(1)][:,1::2]>0,3,-1); return np.einsum("nd,nkd->nk",un((h-mu)*on),CE).argmax(1)//10
def word(h,g,ctx):
    S=score_words(h,g,E,1.25); o=np.empty(n,int)
    for j in range(n): S[j,np.r_[bad,p["s"][j],p["o"][j],ctx[j]].astype(int)]=-1e9; o[j]=sim[S[j].argmax()][p["cand"][j]].argmax()//10
    return o
m=lambda c:boot((c==0)*1.-(c==1),grp)[0]; r=np.random.default_rng(5)
def shuf():
    q=r.permutation(n)
    for i in np.flatnonzero(grp==grp[q]): j=r.choice([x for x in range(n) if grp[q[x]]!=grp[i] and grp[q[i]]!=grp[x]]); q[i],q[j]=q[j],q[i]
    return q
for kind in sys.argv[1:]:
    h=fields(p,kind).astype(float); c=hub(h,g0); x=[hub(h,g0[shuf()]) for _ in range(20)]; a=[m(i) for i in x]; print(f"{kind} HUB engaged: context {m(c):+.3f} switch {switch(c):.3f} | 20 shuffles mean {np.mean(a):+.3f} sd {np.std(a):.3f} max {max(a):+.3f}, switch {np.mean([switch(i) for i in x]):.3f} | none switch {switch(hub(h,0*g0)):.3f}",flush=True)
    c=word(h,g0,p["ctx"]); x=[]
    for _ in range(3): q=shuf(); x.append(word(h,g0[q],[p["ctx"][i] for i in q]))
    a=[m(i) for i in x]; print(f"{kind} WORD lowest: context {m(c):+.3f} switch {switch(c):.3f} | 3 shuffles {np.round(a,3)}, switch {np.mean([switch(i) for i in x]):.3f} | none switch {switch(word(h,0*g0,p['ctx'])):.3f}  ({time.time()-t0:.0f}s)",flush=True)
    print(kind,"K=0: max |S(context) - S(none)| over all words",abs(score_words(h[:200],g0[:200],E,0.)-score_words(h[:200],0*g0[:200],E,0.)).max())
