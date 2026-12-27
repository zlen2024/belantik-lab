from common import *
import optax
NN=neigh(200); Lt=[l[l>0] for l in ctxs]; qt=unit(pool(XT,Lt)); qd=unit(pool(XT,L_dev)); lg=lambda x:-np.logaddexp(0,-x)
att_t=attn(cw,qt,60,2,NN); att_d=attn(pw,qd,60,2,NN); wocc=[np.flatnonzero(cw==i) for i in range(len(pairs))]
def logit(kind,mix,q,att,c):
    """teacher logit; mix,q,att (n,300), c (n,k,300)"""
    d_=lambda a:np.einsum("nd,nkd->nk",a,c)/SD
    if kind=="att": return (d_(unit(mix+2*att))-3.)/1.
    if kind=="and": x=lg((d_(mix)-2.)/.7)+lg((d_(q)-1.)/.7); return x-np.log1p(-np.exp(np.minimum(x,-1e-6)))     # logit of the product of two sigmoids
    if kind=="add": return (d_(unit(mix+.5*q))-3.)/1.
def target_panel(kind): return logit(kind,Mx[pw],qd,att_d,XT[Cd])
ctxnn=np.argsort(-(XT@XT.T),1)[:,1:11]
def batch(r,no=4,nr=60):
    i=np.concatenate([r.choice(w,no) for w in wocc]); w=cw[i]; n=len(i)
    a=NN[w][np.arange(n)[:,None],r.integers(0,nr,(n,8))]; l=np.stack([r.choice(Lt[k],4) for k in i]); b=ctxnn[l,r.integers(0,10,l.shape)]; c=r.choice(np.flatnonzero(okg),(n,4)); c=np.concatenate([a,b,c],1)
    bad=np.zeros(c.shape,bool)
    for x in (0,1): bad|=c==np.array(pairs)[w][:,x:x+1]
    return i,w,c,~bad
def ladF(hh,gc,h2,g,K):
    """same as lad, but the no-candidate logZ is computed once per occurrence"""
    M=16; f=rw.field_f(2*M,K); a=rw.log_R(hh,gc,C); b=rw.log_R(h2,g,C); u=lambda a,x: jnp.stack([a,x],-1).reshape(*x.shape[:-1],2*M)+f
    return rw.logZ(u(jnp.broadcast_to(a,b.shape),b),K)-rw.logZ(u(a,jnp.zeros_like(a)),K)
def sharedF(hh,gc,h2,g,K):
    M=16; f=rw.field_f(M,K); a=rw.log_R(hh,gc,C); b=rw.log_R(h2,g,C); return rw.logZ(a+b+f,K)-rw.logZ(a+f,K)
def vecF(hh,gc,h2,g,K): return ((h2+.1*(gc-3*EM))*(g-EM)).sum(-1)
EM=table(0).mean(0)
def purity(h,E,g3):
    """per wheel: candidate-side preference for sense A minus B, context-side preference, in log R. SCORING ONLY."""
    f=lambda h,g:np.asarray(rw.log_R(jnp.asarray(h),jnp.asarray(g),C)); A=np.array(pairs)
    cd=np.stack([f(h,E[nn[A[:,x]][:,j]]) for x in (0,1) for j in range(10)]).reshape(2,10,len(pairs),-1).mean(1); cd=cd[0]-cd[1]
    lr=f(h[pw],g3); isA=np.isin(s,A[:,0]); cx=np.stack([lr[(pw==i)&isA].mean(0)-lr[(pw==i)&~isA].mean(0) if ((pw==i)&isA).any() and ((pw==i)&~isA).any() else np.full(lr.shape[1],np.nan) for i in range(len(pairs))]); k=~np.isnan(cx[:,0])
    adj=(np.sign(cd[:,1:])==np.sign(cd[:,:-1])).mean(); cor=np.mean([np.corrcoef(cd[i],cx[i])[0,1] for i in np.flatnonzero(k)])
    return dict(sep=float(abs(cd).mean()),balance=float(np.minimum(np.clip(cd,0,None).sum(1),np.clip(-cd,0,None).sum(1)).sum()/abs(cd).sum()*2),adjacent=float(adj),ctx_cand_corr=float(cor))
def train(seed=0,mode="lad",K=1.25,kind="att",steps=1000,lr=.05,mult=3.,shuffle=False,rule="bce",E=None,clip=4.,log=False,oracle=False,nr=60):
    E=table(seed) if E is None else E; gt=mult*pool(E,Lt); gd=mult*pool(E,L_dev); r=np.random.default_rng([seed,11]); fn=dict(lad=ladF,shared=sharedF,vec=vecF)[mode]; Ej=jnp.asarray(E)
    src=r.permutation(len(gt)) if shuffle else np.arange(len(gt)); h=jnp.asarray(r.normal(0,.1,(len(pairs),48)),jnp.float32)
    Sf=lambda h,w,g,c: fn(h[w][:,None],g[:,None],h[w][:,None],Ej[c],K)
    if rule=="bce":
        th=dict(h=h,b=jnp.zeros(()),a=jnp.zeros(())); opt=optax.adam(optax.cosine_decay_schedule(lr,steps,.05)); st=opt.init(th)
        def loss(th,w,g,c,p,m): x=jnp.exp(th["a"])*Sf(th["h"],w,g,c)+th["b"]; return (m*(jnp.logaddexp(0,x)-p*x)).sum()/m.sum()
        @jax.jit
        def step(th,st,*a): v,gr=jax.value_and_grad(loss)(th,*a); up,st=opt.update(gr,st); return optax.apply_updates(th,up),st,v
        for t in range(steps):
            i,w,c,m=batch(r,nr=nr); p=1/(1+np.exp(-logit(kind,Mx[w],qt[i],att_t[i],XT[c])))
            if oracle: tr=XT[np.array(pairs)[w,origin[i]]]; p=1/(1+np.exp(-(np.einsum("nd,nkd->nk",tr,XT[c])/SD-3)))
            th,st,v=step(th,st,w,jnp.asarray(gt[src[i]]),c,jnp.asarray(p,jnp.float32),jnp.asarray(m,jnp.float32))
            if log and t%200==0: print(t,round(float(v),4),round(float(jnp.exp(th["a"])),2),round(float(th["b"]),2),round(time.time()-t0),flush=True)
        h=np.asarray(th["h"])
    else:
        # integer rule: y=floor(8p+u) in 0..8; n = 8 reads of ONE hub of the candidate side ~ Binomial(8, mean P(d_b=+1)); dh = -lr*(n-y)*(count_on-count_off), exact moments stand in for the two count phases
        def reads(h,w,g,c):
            hh=h[w][:,None]; M=16; f=rw.field_f(2*M if mode=="lad" else M,K); a=rw.log_R(hh,g[:,None],C); b=rw.log_R(hh,Ej[c],C); a=jnp.broadcast_to(a,b.shape)
            if mode=="lad": return rw.marginals(jnp.stack([a,b],-1).reshape(*b.shape[:-1],2*M)+f,K)[...,1::2].mean(-1)
            return rw.marginals(a+b+f,K).mean(-1)
        @jax.jit
        def step(h,k,w,g,c,y,m,l):
            q=reads(h,w,g,c); n=jax.random.binomial(k,8,jnp.clip(q,0,1)) if rule=="int" else y*0
            e=((y-n)*m) if rule=="int" else (y-(y*m).sum(1,keepdims=True)/m.sum(1,keepdims=True))*m
            e=jax.lax.stop_gradient(e); gr=jax.grad(lambda h:(e*Sf(h,w,g,c)).sum())(h); return jnp.clip(h+l*gr,-clip,clip)
        key=jax.random.key(seed)
        for t in range(steps):
            i,w,c,m=batch(r,nr=nr); p=1/(1+np.exp(-logit(kind,Mx[w],qt[i],att_t[i],XT[c]))); y=np.floor(8*p+r.random(p.shape)); key,k=jax.random.split(key)
            h=step(h,k,w,jnp.asarray(gt[src[i]]),c,jnp.asarray(y,jnp.float32),jnp.asarray(m,jnp.float32),lr*max(1-t/steps,.05))
        h=np.asarray(h)
    score=lambda G: np.asarray(jax.jit(Sf)(jnp.asarray(h),pw,jnp.asarray(G),Cd))
    return h,score,gd
