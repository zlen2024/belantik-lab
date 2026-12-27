"""Surrogate training (old DEV): exact shared-error rule + Gaussian noise with the EXACT per-pair, per-dimension variance of each clamped sampler.
python surr.py D POS seeds arm...   arm = exact | w2v | med:on:off:free | dir:onpos:onneg:off_word:free | y1:... (r from one hub sample)"""
import sys, numpy as np, jax, jax.numpy as jnp, rw, blocks as BL
D,POS=int(sys.argv[1]),int(sys.argv[2]); seeds=[int(s) for s in sys.argv[3].split(",")]; LR=[float(x) for x in sys.argv[4].split(",")]
K,KN,BT,V,M=.5,5,256,1000,D//4; T=np.tanh(1.); A=np.arctanh(np.sqrt(T)); PV={8:.19,32:.125}[D]**2*32
z=np.load("../sgns_spin_v1/runs/data.npz"); fit=z["fit_pairs"]; steps=POS//BT; rw.field_f(M,K); lab=jnp.tile(jnp.arange(6)==0,BT).astype(jnp.float32)
sg=lambda x:jax.nn.sigmoid(2*x)
def direct(h,g):
    l=(sg(g+1)-sg(g-1))*(sg(h+1)-sg(h-1)); return (1+l)/(1-l)
def step(arm,o,p,a):
    lr,n1,n0,noff,vp=o; w,x,s,k=a; h,g=p[0][w],p[1][x]
    if arm=="w2v": dh,dg=BL.w2v_grad(BL.OFFSET)(k,h,g,lab); return (p[0].at[w].add(-lr*s*dh),p[1].at[x].add(-lr*s*dg)),None
    k=jax.random.split(k,6); N=jax.random.normal; th,tg=jnp.tanh(h),jnp.tanh(g); q=1+T*th*tg; P=rw.readout(h,g,K,4)
    ms,mt=(th+T*tg)/q,(tg+T*th)/q; of=(th,tg)
    if arm=="y1": P=jax.random.bernoulli(k[0],jnp.clip(P,0,1)).astype(jnp.float32)
    elif arm!="exact": P=P+jnp.sqrt(vp)*N(k[0],P.shape)
    if arm!="exact":
        n=jnp.where(lab>0,n1,n0)[:,None]; f=(8.2,8.2) if arm=="med" else (direct(h,g)/2,)*2      # 2 replicas
        ms,mt=(m+jnp.sqrt(fi*(1-m*m).clip(0)/n)*N(kk,m.shape) for m,fi,kk in ((ms,f[0],k[1]),(mt,f[1],k[2])))
        if arm=="med": of=(th+jnp.sqrt((1-th**2)/noff)*N(k[3],th.shape),tg+jnp.sqrt((1-tg**2)/noff)*N(k[4],tg.shape))
        else:
            mm=jnp.tanh(jnp.stack(p)); mm=mm+jnp.sqrt((1-mm**2)/noff)*N(k[5],mm.shape); of=(mm[0][w],mm[1][x])   # one off chain per word per batch
    r=(P-lab)[:,None]
    return (p[0].at[w].add(-lr*s*r*(ms-of[0])),p[1].at[x].add(-lr*s*r*(mt-of[1]))),None
from functools import partial
@partial(jax.jit,static_argnums=0)
def run(arm,o,p,xs): return jax.lax.scan(lambda p,a:step(arm,o,p,a),p,xs)[0]
d,dn=z["dev_pairs"][::2],z["dev_neg"][::2,:10]; sc=jax.jit(lambda h,g:rw.readout(h,g,K,4)); dot=jax.jit(lambda h,g:(h*g).sum(-1))
def gain(p,arm):
    S=dot if arm=="w2v" else sc
    f=lambda a,b:np.asarray(S(p[0][a],p[1][b])); s=f(d[:,0],d[:,1]); return float(np.mean([np.mean((s>t)+.5*(s==t)) for t in (f(d[:,0],dn[:,k]) for k in range(10))]))-.5
data={}
for s in seeds:
    r=np.random.default_rng([s,2]); pos=fit[r.integers(0,len(fit),(steps,BT))]; neg=r.choice(V,(steps,BT,KN),p=z["noise"])
    data[s]=(jnp.asarray(np.repeat(pos[...,:1],6,2).reshape(steps,-1),jnp.int32),jnp.asarray(np.concatenate([pos[...,1:],neg],2).reshape(steps,-1),jnp.int32),jnp.asarray((1-np.arange(steps)/steps).clip(1e-3),jnp.float32),jax.random.split(jax.random.key(77+s),steps))
for a in sys.argv[5:]:
    t=a.split(":"); arm=t[0]; v=[float(x) for x in t[1:]]
    o=(1.,1.,1.,0.) if not v else (v[0],v[0],v[1],PV/v[2]) if arm=="med" else (v[0],v[1],v[2],PV/v[3])
    out={lr:[gain(run(arm,(lr,*o),tuple(jnp.asarray(q,jnp.float32) for q in np.random.default_rng([s,1]).normal(0,.1,(2,V,D))),data[s]),arm) for s in seeds] for lr in (LR if arm!="w2v" else (.07,.1))}
    print(f"D{D} {POS} {a:24s}"," | ".join(f"lr{lr}: {np.mean(g):.4f} ("+" ".join(f"{x:.4f}" for x in g)+")" for lr,g in out.items()),flush=True)
