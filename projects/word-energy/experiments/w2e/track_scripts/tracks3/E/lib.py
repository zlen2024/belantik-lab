"""Teacher pairs (gnews, V=5000, centred cosine, top-100, tau .1; 5% + 5% of undirected edges held out as val / rep), exact and surrogate wheel training, evaluation."""
import os,sys,json,time,itertools,jax,jax.numpy as jnp,numpy as np
P=os.path.dirname(os.path.abspath(__file__)); TJ=float(np.tanh(1.)); KNB,TAU,B,CH=100,.1,1024,100
def teacher():
    f=P+"/data.npz"
    if not os.path.exists(f):
        z=np.load("../sgns_distill_v1/runs/teacher.npz"); ok=z["gnews_ok"][:5000]; X=z["gnews"][:5000].astype(np.float32)[ok]; X/=np.linalg.norm(X,axis=1,keepdims=True); X-=X.mean(0); X/=np.linalg.norm(X,axis=1,keepdims=True)
        n=len(X); S=X@X.T; np.fill_diagonal(S,-9); top=np.argsort(-S,1)[:,:KNB]; r=np.random.default_rng(1).random((n,n),np.float32); r=np.triu(r,1); r=r+r.T; h=np.take_along_axis(r,top,1)
        part=np.where(h<.05,1,np.where(h<.1,2,0)).astype(np.int8); w=np.exp(np.take_along_axis(S,top,1)/TAU)*(part==0); cdf=np.cumsum(w,1); cdf/=cdf[:,-1:]; p=w/w.sum(1,keepdims=True); q=np.bincount(top.ravel(),p.ravel(),n); q/=q.sum()
        from pipe import dev_set
        d,neg,_=dev_set(5000); m=np.full(5000,-1); m[ok]=np.arange(n); d,neg=m[d],m[neg]; g=(d>=0).all(1)&(neg>=0).all(1)
        np.savez(f,X=X,top=top.astype(np.int16),part=part,cdf=cdf.astype(np.float32),q=q,d=d[g][:30000].astype(np.int16),neg=neg[g][:30000].astype(np.int16),words=z["words"][:5000][ok])
    return np.load(f)
Z=teacher(); X,top,part=Z["X"],Z["top"].astype(int),Z["part"]; n=len(X); q=Z["q"]
def parse(t): a,_,k=t.partition(":"); return a,[float(x) for x in k.split(",")] if k else []
def edges(t,M):
    a,k=parse(t)
    if a=="chain": return [(i,i+1,k[0]) for i in range(M-1)]
    if a=="ring": return [(i,i+1,k[0]) for i in range(M-1)]+[(0,M-1,k[0])]
    if a=="skip": return [(i,i+1,k[0]) for i in range(M-1)]+[(i,i+2,k[1]) for i in range(M-2)]
    W=2 if a=="ladder" else int(a[4:]); return [(i,i+W,k[0]) for i in range(M-W)]+[(i,i+1,k[-1]) for i in range(M-1) if i%W!=W-1]
comb=lambda a,b:(a+b)/(1+a*b)
def chain_msgs(e,TK):
    f=lambda a,e:(lambda x:(TK*x,x))(comb(e,a)); a,x=jax.lax.scan(f,jnp.zeros_like(e[0]),e); return x
def marg(t):
    """e = tanh(u/2), shape (M,N) -> mean spin of every hub, same shape."""
    a,k=parse(t)
    if a=="chain":
        TK=float(np.tanh(k[0]))
        def f(e):
            if TK==0: return e
            x=chain_msgs(e,TK); g=lambda b,e:(TK*comb(e,b),b); _,b=jax.lax.scan(g,jnp.zeros_like(e[0]),e,reverse=True); return comb(x,b)
        return f
    if a=="rigid": return lambda e: jnp.broadcast_to(jnp.tanh(jnp.arctanh(e.clip(-.999999,.999999)).sum(0)),e.shape)
    if a=="ring":                                                         # condition on hub 0
        TK=float(np.tanh(k[0])); c2=marg(f"chain:{k[0]}")
        def f(e):
            r=[]
            for s in (1.,-1.):
                e2=e[1:].at[0].set(comb(e[1],s*TK)); e2=e2.at[-1].set(comb(e2[-1],s*TK)); r.append((e2,c2(e2)))
            # weight of y0=s: message through the open path 1..M-1 with both ends tied to s
            def lz(s):
                x=jnp.zeros_like(e[0]); l=0.; x0=s*TK
                def g(c,e): a,l=c; l=l+jnp.log1p(a*e); return (TK*comb(e,a),l),None
                (a,l),_=jax.lax.scan(g,(jnp.full_like(e[0],x0),jnp.zeros_like(e[0])),e[1:]); return l+jnp.log1p(s*a)
            m0=jnp.tanh((lz(1.)-lz(-1.))/2+jnp.arctanh(e[0].clip(-.999999,.999999))); return jnp.concatenate([m0[None],(1+m0)/2*r[0][1]+(1-m0)/2*r[1][1]])
        return f
    W=2 if a in("skip","ladder") else int(a[4:]); S=np.array(list(itertools.product((-1.,1.),repeat=W))); A=np.zeros(len(S)); Bm=np.zeros((len(S),)*2)
    for i,j,K in edges(t,3*W):
        if i//W==1 and j//W==1: A+=K*S[:,i%W]*S[:,j%W]
        if i//W==1 and j//W==2: Bm+=K*S[:,i%W][:,None]*S[:,j%W][None]
    A=jnp.asarray(np.exp(A-A.max()),jnp.float32); Bm=jnp.asarray(np.exp(Bm-Bm.max()),jnp.float32); S=jnp.asarray(S,jnp.float32)
    def f(e):
        M,N=e.shape; e=e.reshape(M//W,W,N); w=A[:,None]*jnp.prod(1+S[None,:,:,None]*e[:,None],2); nz=lambda x:x/x.sum(0)
        fw=lambda a,w:(lambda x:(x,x))(nz((Bm.T@a)*w)); a0=nz(w[0]); _,a=jax.lax.scan(fw,a0,w[1:]); a=jnp.concatenate([a0[None],a])
        bk=lambda b,w:(lambda x:(x,x))(nz(Bm@(b*w))); b0=jnp.ones_like(a0); _,b=jax.lax.scan(bk,b0,w[1:],reverse=True); b=jnp.concatenate([b,b0[None]]); p=a*b; p=p/p.sum(1,keepdims=True)
        return jnp.einsum("msn,sw->mwn",p,S).reshape(M,N)
    return f
def base_f(t,M):
    if parse(t)[0]=="rigid": return -float(np.log(5))/M
    g=jax.jit(marg(t)); lo,hi=-10.,3.
    for _ in range(40): x=(lo+hi)/2; p=float((1+g(jnp.full((M,1),np.tanh(x/2),jnp.float32))).mean()/2); lo,hi=(x,hi) if p<1/6 else (lo,x)
    return (lo+hi)/2
def ffbs(key,e,TK,nr):
    """nr independent joint draws of a chain's hubs; mean of [y=+1] per hub."""
    x=chain_msgs(e,TK); M,N=e.shape; U=jax.random.uniform(key,(M,nr,N))
    s=jnp.where(U[-1]<(1+x[-1])/2,1.,-1.)
    def bk(s,a): x,u=a; r=jnp.where(u<(1+comb(x,s*TK))/2,1.,-1.); return r,r.mean(0)
    _,m=jax.lax.scan(bk,s,(x[:-1],U[:-1]),reverse=True); return jnp.concatenate([m,s.mean(0)[None]])
def hub_e(th,tg,c,f): y=TJ*th*tg; R=jnp.exp(f)*jnp.prod((1+y).reshape(*y.shape[:-1],-1,c),-1); return y,(R-1)/(R+1)
def train(arm,t,D,lr,seed,pos,c=3,nr=8,S=512):
    """arm: w2v | own (exact) | surr (P from nr joint hub draws, moments with count noise of S sweeps, tau_on 1.3)."""
    st=pos//B//CH*CH; cdf,cq=jnp.asarray(Z["cdf"]),jnp.asarray(np.cumsum(q),jnp.float32); tp=jnp.asarray(top); M=D//c; lab=(jnp.arange(6)==0).astype(jnp.float32)[:,None]
    p=tuple(jnp.asarray(a) for a in np.random.default_rng([seed,1]).normal(0,.1,(2,n,D)).astype(np.float32)); ks=jax.random.split(jax.random.key(seed+50),st)
    if arm!="w2v": f=base_f(t,M); mg=marg(t); TK=float(np.tanh(parse(t)[1][0])) if ":" in t else 0
    def step(p,a):
        k,l=a; k=jax.random.split(k,7); w=jax.random.randint(k[0],(B,),0,n); u=jax.random.uniform(k[1],(B,1)); v=tp[w,(cdf[w]<u).sum(1).clip(0,KNB-1)]; ng=jnp.searchsorted(cq,jax.random.uniform(k[2],(B,5))).clip(0,n-1); x=jnp.concatenate([v[:,None],ng],1)
        h=p[0][w][:,None]; g=p[1][x]
        if arm=="w2v": r=jax.nn.sigmoid((h*g).sum(-1,keepdims=True)-np.log(5))-lab; dh,dg=(r*g).sum(1),r*h
        else:
            th,tg=jnp.tanh(h),jnp.tanh(g); y,e=hub_e(th,tg,c,f); e=e.reshape(-1,M).T; rk=jax.random.wrap_key_data(jnp.concatenate([jax.random.key_data(k[4]),jax.random.key_data(k[5])]),impl='unsafe_rbg'); m=ffbs(rk,e,TK,nr) if arm=="surr" else mg(e); r=jnp.repeat(((1+m)/2).T.reshape(B,6,M)-lab,c,-1)
            a=TJ*tg*(1-th**2)/(1+y); b=TJ*th*(1-tg**2)/(1+y)
            if arm=="surr":
                nz=lambda i,sh:(jax.random.uniform(jax.random.fold_in(rk,i),sh)-.5)*12**.5      # uniform noise, unit variance; fast rbg generator
                sd=lambda on,off:jnp.sqrt((1.3*(1-on**2)+1-off**2).clip(0)/S); a=a+sd(th+a,th)*nz(1,a.shape); b=b+sd(tg+b,tg)*nz(2,b.shape)
            dh=(r*a).sum(1); dg=r*b
        return (p[0].at[w].add(-l*dh),p[1].at[x.reshape(-1)].add(-l*dg.reshape(-1,D))),None
    ch=jax.jit(lambda p,a:jax.lax.scan(step,p,a)[0]); ls=jnp.asarray(lr*(1-np.arange(st)/st).clip(1e-3),jnp.float32)
    for a in range(0,st,CH): p=jax.block_until_ready(ch(p,(ks[a:a+CH],ls[a:a+CH])))
    return np.stack([np.asarray(a) for a in p])
def unit(E): E=E-E.mean(0); return E/np.linalg.norm(E,axis=1,keepdims=True)
_r=np.random.default_rng(5); _E={k:np.stack([(a:=np.argwhere(part==v))[:,0],top[a[:,0],a[:,1]]],1) for k,v in (("val",1),("rep",2))}; _E={k:v[_r.permutation(len(v))[:20000]] for k,v in _E.items()}; _N={k:np.searchsorted(np.cumsum(q),_r.random((20000,10))).clip(0,n-1) for k in _E}
_RW=_r.integers(0,n,(300000,2)); _RW=_RW[_RW[:,0]!=_RW[:,1]]; rank=lambda x:np.argsort(np.argsort(x)); cosT=(X[_RW[:,0]]*X[_RW[:,1]]).sum(1)
def auc(f,d,neg): s=f(d[:,0],d[:,1]); return float(np.mean([((s>(u:=f(d[:,0],neg[:,k])))+.5*(s==u)).mean() for k in range(neg.shape[1])]))-.5
def evaluate(U,own=None):
    """U: unit vectors for the cosine reading; own: trained pair score."""
    cos=lambda a,b:(U[a]*U[b]).sum(1); r={"rsa":float(np.corrcoef(rank(cos(*_RW.T)),rank(cosT))[0,1])}; S=U@U.T; np.fill_diagonal(S,-9); tp=np.argpartition(-S,10,1)[:,:10]; r["rec10"]=float(np.mean([len(np.intersect1d(a,b[:10])) for a,b in zip(tp,top)])/10)
    I=np.repeat(np.arange(n)[:,None],KNB,1); S[I[part!=2],top[part!=2]]=-9; tp=np.argpartition(-S,10,1)[:,:10]; H=np.zeros((n,n),bool); H[I[part==2],top[part==2]]=1; r["hold10"]=float(np.take_along_axis(H,tp,1).sum()/np.minimum(H.sum(1),10).sum())  # recall@10 of held-out neighbours after removing train/val neighbours
    for nm,f in (("cos",cos),("own",own)):
        if f is None: continue
        for k in _E: r[f"{k}_{nm}"]=auc(f,_E[k],_N[k])
        r[f"corp_{nm}"]=auc(f,Z["d"].astype(int),Z["neg"].astype(int))
    return {k:round(v,4) for k,v in r.items()}
def own_score(E,arm,t,c):
    if arm=="w2v": return lambda a,b:(E[0][a]*E[1][b]).sum(1)
    D=E.shape[-1]; f=base_f(t,D//c); mg=marg(t); th,tg=np.tanh(E); g=jax.jit(lambda a,b:(1+mg(hub_e(a,b,c,f)[1].T)).mean(0)/2); return lambda a,b:np.asarray(g(th[a],tg[b]))
def run(arm,t,D,lr,seed,pos,c=3,nr=8,S=512):
    job=f"{arm} {t} {D} {lr} {seed} {pos} {c}"+(f" {nr} {S}" if arm=="surr" else ""); OUT=P+"/res.jsonl"
    if os.path.exists(OUT) and any(json.loads(l)["job"]==job for l in open(OUT)): return
    t0=time.time(); E=train(arm,t,D,lr,seed,pos,c,nr,S); s=time.time()-t0; r=dict(job=job,**evaluate(unit(np.concatenate(E,1)),own_score(E,arm,t,c)),maxabs=round(float(abs(E).max()),2),sec=round(s),tot=round(time.time()-t0)); print(json.dumps(r),flush=True); open(OUT,"a").write(json.dumps(r)+"\n")
    np.save(P+"/emb/"+job.replace(" ","_").replace(":","-")+".npy",E.astype(np.float16)); return r
