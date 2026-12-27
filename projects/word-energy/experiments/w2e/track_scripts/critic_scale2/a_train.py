"""OLD v1 DEV only. 3 seeds; shared vs own error, K=0/.5, surrogate noise."""
import sys, json, time
X="C:/Users/MuhamadDanielHakimiB/Desktop/master/projects/word-energy/experiments/w2e/sgns_scale_v1"
sys.path.insert(0,X)
import jax, jax.numpy as jnp, numpy as np, rw
z=np.load(X+"/../sgns_spin_v1/runs/data.npz"); fit,noise=z["fit_pairs"],z["noise"]; d,dn=z["dev_pairs"],z["dev_neg"]
sub=np.random.default_rng(0).choice(len(d),min(len(d),40000),replace=False); d,dn=d[sub],dn[sub][:,:5]
V,B,NK,c=1000,256,5,4; steps=600000//B
def data(seed):
    r=np.random.default_rng([seed,2]); pos=fit[r.integers(0,len(fit),(steps,B))]; neg=r.choice(V,(steps,B,NK),p=noise)
    return jnp.asarray(np.repeat(pos[...,:1],NK+1,2).reshape(steps,-1)),jnp.asarray(np.concatenate([pos[...,1:],neg],2).reshape(steps,-1))
label=jnp.tile(jnp.arange(NK+1)==0,B).astype(jnp.float32)
def make(arm,K,D,sP=0.,sM=0.,a=0.,b=1.):
    M=D//c; F=rw.field_f(M,K) if arm!="w2v" else 0
    def grad(k,h,g):
        if arm=="w2v":
            r=jax.nn.sigmoid((h*g).sum(-1)-np.log(5))-label; return r[:,None]*g,r[:,None]*h
        u,vjp=jax.vjp(lambda h,g:rw.log_R(h,g,c),h,g); P=rw.marginals(u+F,K)
        if arm=="shared": P=jnp.repeat(P.mean(-1,keepdims=True),M,1)
        r=P-label[:,None]
        if sP or sM or a or b!=1:
            k=jax.random.split(k,3); r=a+b*P+sP*jax.random.normal(k[0],(len(h),1))-label[:,None]
            dh,dg=vjp(jnp.ones_like(u)); q=jnp.repeat(r,c,1)
            return q*(dh+sM*jax.random.normal(k[1],h.shape)),q*(dg+sM*jax.random.normal(k[2],h.shape))
        return vjp(r.astype(u.dtype))
    @jax.jit
    def run(p,w,x,lrs,ks):
        def step(p,q):
            w,x,lr,k=q; dh,dg=grad(k,p[0][w],p[1][x]); return (p[0].at[w].add(-lr*dh),p[1].at[x].add(-lr*dg)),None
        return jax.lax.scan(step,p,(w,x,lrs,ks))[0]
    sc=jax.jit((lambda h,g:(h*g).sum(-1)) if arm=="w2v" else (lambda h,g:rw.readout(h,g,K,c)))
    return run,sc
def auc(sc,p,nz=0.):
    r=np.random.default_rng(1); s=lambda a,b:np.asarray(sc(p[0][a],p[1][b]))+(nz*r.normal(size=len(a)) if nz else 0)
    sp=s(d[:,0],d[:,1]); return float(np.mean([((sp>(n:=s(d[:,0],dn[:,j])))+.5*(sp==n)).mean() for j in range(5)])-.5)
def go(name,arm,K,D,lrs_,seeds=(0,1,2),nz=0.,**kw):
    run,sc=make(arm,K,D,**kw); 
    for lr in lrs_:
        G=[];N=[]
        for s in seeds:
            w,x=DATA[s]; p=tuple(jnp.asarray(v,jnp.float32) for v in np.random.default_rng([s,1]).normal(0,.1,(2,V,D)))
            p=run(p,w,x,jnp.asarray(lr*(1-np.arange(steps)/steps).clip(1e-3),jnp.float32),jax.random.split(jax.random.key(s),steps)); G.append(auc(sc,p))
            if nz: N.append(auc(sc,p,nz))
        print(json.dumps(dict(name=name,K=K,D=D,lr=lr,mean=round(np.mean(G),4),seeds=np.round(G,4).tolist(),noisy_readout=np.round(N,4).tolist())),flush=True)
if __name__=="__main__":
    DATA={s:data(s) for s in range(3)}; t=time.time()
    for D in map(int,sys.argv[1].split(",")):
        go("w2v","w2v",0,D,(.14,.2))
        for K in (.5,0.): go("shared","shared",K,D,(.2,.28,.4),nz=.17 if D==8 else .12)
        go("own","own",.5,D,(.2,.28,.4))
    print(round(time.time()-t),"s")
