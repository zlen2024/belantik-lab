"""Track F: what does the DEV panel measure? Hand-split fields use true identities = ORACLE."""
import sys; from pathlib import Path
src=(Path(__file__).resolve().parents[1]/"plan/probe3.py").read_text(encoding="utf8").replace("sys.argv[1]","'x'")
pre=src.split('for tn,T in (("spin",E0)')[0]; exec(pre)
art=np.load(W/"sgns_vocab5k_v1/runs/data/art_dev.npy"); aid=lambda p: np.searchsorted(art,p,"right")-1
# rebuild rows with positions: same rng order as the probe is not needed; own fixed seed
r=np.random.default_rng(7); rows=[]; pos=[]; far=[]
okw=lambda x,s_,o_: 100<=x<V and ok[x] and x not in (s_,o_)
for a,b in pairs:
    for s_,o_ in ((a,b),(b,a)):
        for p in r.permutation(where[s_])[:4]:
            l=[x for x in S[max(0,p-8):p+9] if okw(x,s_,o_)]
            if len(l)<3: continue
            l=np.array(l); near=np.setdiff1d(nn[l[np.argsort(-idf(l))[:3]]].ravel(),np.r_[nn[s_],nn[o_],s_,o_]); near=r.permutation(near)[:10]
            if len(near)<10: continue
            k=aid(p); q=np.r_[np.arange(art[k],max(art[k],p-100)),np.arange(min(art[k+1],p+100),art[k+1])]
            q=[i for i in q if okw(S[i],s_,o_)]
            if len(q)<50: continue
            i0=r.integers(0,len(q)-len(l)+1); rows.append((s_,o_,l,near)); pos.append(k); far.append(S[np.array(q[i0:i0+len(l)])])   # a window of the SAME article, >=100 tokens away
s=np.array([x[0] for x in rows]); o=np.array([x[1] for x in rows]); Cd=np.stack([np.r_[nn[x[0]],nn[x[1]],x[3]] for x in rows]); grp=np.array([min(x[0],x[1]) for x in rows]); perm=r.permutation(len(rows)); isA=np.isin(s,first); pos=np.array(pos)
print("rows",len(rows),"pairs",len(np.unique(grp)))
na=[len(set(aid(np.array(where[x])))) for p in pairs for x in p]; print("articles per sense word in DEV: median",np.median(na),"share <=2",np.mean(np.array(na)<=2))
hit=np.array([len(set(l)&set(nn[a])) for (a,b,l,_) in rows])>0; hito=np.array([len(set(l)&set(nn[b])) for (a,b,l,_) in rows])>0
print("context literally contains a TRUE-sense candidate",hit.mean().round(3)," an other-sense candidate",hito.mean().round(3))
bal=[(grp==i)&(s==i) for i in np.unique(grp)]; nA=np.array([x.sum() for x in bal]); nT=np.array([(grp==i).sum() for i in np.unique(grp)]); print("pairs with equal occurrences per sense",np.mean(nA*2==nT).round(3))
def poolL(T,L): return np.stack([(idf(l)[:,None]*T[l]).sum(0)/idf(l).sum() for l in L]).astype(np.float32)
Ls={"window":[x[2] for x in rows],"far window, same article":far,"window minus candidate words":[np.array([z_ for z_ in l if z_ not in set(nn[a])|set(nn[b])] or list(l)) for (a,b,l,_) in rows],"shuffled":[rows[i][2] for i in perm]}
mask=np.repeat(np.arange(16)<8,3); H=lambda T:(np.where(isA[:,None],T[s],T[o]),np.where(isA[:,None],T[o],T[s]))
Xf=X.astype(np.float32); R={}
def add(name,sc): rep(name,sc); g_,b_,c_=sc[:,:10,None],sc[:,None,10:20],sc[:,None,20:]; R[name]=[np.array([q[grp==i].mean() for i in np.unique(grp)]) for q in (((g_>b_)+.5*(g_==b_)).mean((1,2)),((g_>c_)+.5*(g_==c_)).mean((1,2)))]
def chain(u,Ks):
    Wm=[jnp.exp(k*jnp.array([[1.,-1.],[-1.,1.]])-abs(k)) for k in Ks]; w0=lambda x: jax.nn.softmax(jnp.stack([jnp.zeros_like(x),x],-1),-1)
    v=w0(u[...,0]); L=jax.nn.softplus(u[...,0])
    for b in range(1,u.shape[-1]): v=(v@Wm[b-1])*w0(u[...,b]); m=v.sum(-1); v=v/m[...,None]; L=L+jnp.log(m)+jax.nn.softplus(u[...,b])
    return L

# no sense split anywhere: ONE mean vector per pseudo-word. Rule: candidate must be a neighbour of w (soft shortlist at its rank-N similarity), then rank by context.
SPL=np.random.default_rng(3).permutation(150)<75
def xfit(name,grid):   # choose setting on one half of the pairs (M), score on the other half
    k=list(grid); M_=np.array([[(R[q][0]+R[q][1])/2 for q in k]])[0]; S_=np.array([R[q][0] for q in k]); T_=np.array([R[q][1] for q in k]); out=np.zeros((3,150)); ch=[]
    for h in (SPL,~SPL): i=M_[:,h].mean(1).argmax(); ch.append(k[i]); out[:,~h]=S_[i][~h],T_[i][~h],M_[i][~h]
    R["XFIT "+name]=[out[0],out[1]]; print(f"## {name:44s} cross-fit SENSE {out[0].mean():.3f} TOPIC {out[1].mean():.3f} M {out[2].mean():.3f} ± {out[2].std()/150**.5:.3f}  chosen {[c[-22:] for c in ch]}",flush=True)
_rep=rep; 
def rep(*a_): pass
for ln in ("window","window minus candidate words","far window, same article","shuffled"):
    L=Ls[ln]
    for tn,T,TC in (("PCA-48",pca,pca),("spin table",E0,E0)):
        g=poolL(TC,L); w=n((T[s]+T[o])/2); c=n(T[Cd]); cg=np.einsum("nd,nkd->nk",n(g),c); cw=np.einsum("nd,nkd->nk",w,c); full=np.sort(w@n(T).T,1)[:,::-1]; G1=[]; G2=[]
        for lam in (0.,.1,.25,.5,1.): k=f"{ln}|{tn}|add {lam}"; add(k,cw+lam*cg); G1.append(k)
        for N in (30,100,300):
            for be in (10.,30.,100.):
                k=f"{ln}|{tn}|short N={N} b={be}"; add(k,-np.logaddexp(0,-be*(cw-full[:,N][:,None]))+5*cg); G2.append(k)
        xfit(f"{ln}: {tn} add",G1); xfit(f"{ln}: {tn} shortlist",G2)
    gE=poolL(E,L); Aa,Bb=H(E); wo=np.where(mask,Aa,Bb); wm=(E[s]+E[o])/2
    add(ln+"|ORACLE ladder",f(LF,wo,3*gE,1.25)); add(ln+"|ORACLE sharedK",f(SF,wo,3*gE,1.25))
    q=R[ln+"|ORACLE ladder"]; print(ln,"ORACLE-split ladder SENSE %.3f TOPIC %.3f M %.3f"%(q[0].mean(),q[1].mean(),(q[0].mean()+q[1].mean())/2))
    for tn in ("PCA-48","spin table"):
        z_=R[f"XFIT {ln}: {tn} shortlist"]; d_=(z_[0]+z_[1]-q[0]-q[1])/2; b_=np.random.default_rng(0).choice(d_,(4000,150)).mean(1); print(f"   shortlist({tn}, NO oracle) - ORACLE ladder: M {d_.mean():+.3f} [{np.quantile(b_,.025):+.3f},{np.quantile(b_,.975):+.3f}]")
