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
Aa,Bb=H(E); w=np.where(mask,Aa,Bb)
def ladS(G,K,flip):   # ladder with the single block-boundary edge (hub 15-16) set to -K
    j=lambda x: jnp.asarray(x); a=rw.log_R(j(w[:,None]),j(G[:,None]),C); b=rw.log_R(j(w[:,None]),j(E[Cd]),C); Ks=[K]*31; Ks[15]=flip*K; f_=rw.field_f(32,K)
    u=lambda x: jnp.stack(jnp.broadcast_arrays(a,x),-1).reshape(*b.shape[:-1],32)+f_; return np.asarray(chain(u(b),Ks)-chain(u(jnp.zeros_like(b)),Ks))
def sh32(G,K):        # shared hub with the same number of hubs and w copies as the ladder: every wheel twice, evidence split evenly is not needed at K=0
    j=lambda x: jnp.asarray(x); a=rw.log_R(j(w[:,None]),j(G[:,None]),C); b=rw.log_R(j(w[:,None]),j(E[Cd]),C); f_=rw.field_f(32,1.25); a=jnp.broadcast_to(a,b.shape); return np.asarray(rw.logZ(a+b+f_,K)-rw.logZ(a+f_,K))
for ln,L in Ls.items():
    print("== context:",ln)
    gp,gX,gE=poolL(pca,L),poolL(Xf,L),poolL(E,L); cp=n(pca[Cd])
    add(ln+" | NO WORD, context only, teacher cosine",np.einsum("nd,nkd->nk",n(gX),n(Xf[Cd]))); add(ln+" | NO WORD, context only, PCA-48",np.einsum("nd,nkd->nk",n(gp),cp))
    A,B=H(pca); pa,pb=(n(A)*n(gp)).sum(-1),(n(B)*n(gp)).sum(-1); q=1/(1+np.exp(-5*(pa-pb)))[:,None]; add(ln+" | ORACLE two PCA vectors b=5",np.einsum("nd,nkd->nk",q*n(A)+(1-q)*n(B),cp))
    add(ln+" | ORACLE split ladder K=1.25 x3",f(LF,w,3*gE,1.25)); add(ln+" | ORACLE split shared K=0 x3",f(SF,w,3*gE,0.))
    if ln=="window":
        add("ladder via my chain() (must equal above)",ladS(3*gE,1.25,1)); add("ladder, boundary edge cut",ladS(3*gE,1.25,0)); add("ladder, boundary edge = -K",ladS(3*gE,1.25,-1))
        for m in (1,2,4,6,8): add(f"shared K=0 x{m}",f(SF,w,m*gE,0.))
        for K in (.3,.6,1.25): add(f"shared K={K} x3",f(SF,w,3*gE,K))
        for fo in (-1.,0.,1.):  # shared K=0 with its bias as a free setting
            j=lambda x: jnp.asarray(x); a=rw.log_R(j(w[:,None]),j(3*gE[:,None]),C); b=rw.log_R(j(w[:,None]),j(E[Cd]),C); ff=rw.field_f(16,0.)+fo; add(f"shared K=0 x3 bias {fo:+}",np.asarray((jax.nn.softplus(a+b+ff)-jax.nn.softplus(a+ff)).sum(-1)))
        w0=(T_:=(pca[s]+pca[o])/2); 
        for lam in (0.,.25): add(f"PCA mean word lam={lam}",np.einsum("nd,nkd->nk",n(w0)+lam*n(gp),cp))
P_=lambda a: f"{a.mean():+.3f} SD {a.std(ddof=1):.3f} n80%(d=.02) {int(np.ceil((2.8*a.std(ddof=1)/.02)**2))}"
l0=R["window | ORACLE split ladder K=1.25 x3"]
for k in ("window | ORACLE split shared K=0 x3","window | ORACLE two PCA vectors b=5","shuffled | ORACLE split ladder K=1.25 x3","far window, same article | ORACLE split ladder K=1.25 x3","ladder, boundary edge = -K","shared K=1.25 x3"): print("ladder -",k,"SENSE",P_(l0[0]-R[k][0]),"M",P_((l0[0]+l0[1]-R[k][0]-R[k][1])/2))
print("s",round(time.time()-t0))
