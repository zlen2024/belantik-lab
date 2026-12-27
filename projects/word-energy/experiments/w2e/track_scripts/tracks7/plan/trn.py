"""V 5,000 pilot rows, 4.67M pairs, s 1.2 lr .8, exact clamped moments; only the HUB READING carries sampling noise. trn.py arm:seed ...
spin | lut: exact.  spinN: mean of N independent exact chain samples (forward sampling; THRML 512/8/128 is worth about 3).  lutR: binomial 32 x R reads at K = 0, then the lookup."""
import sys,time,json; t0=time.time(); sys.path.insert(0,"C:/Users/MuhamadDanielHakimiB/Desktop/master/projects/word-energy/.tmp/tracks6/critic"); from lib import *
import sim,lut,jax,jax.numpy as jnp; from sim import rw,c; M=32; f0,f1=lut.f0,lut.f1; gx=jnp.asarray(lut.gx,jnp.float32); lx=jnp.asarray(lut.x,jnp.float32)
W2=jnp.exp(1.25*(jnp.array([[1.,-1.],[-1.,1.]])-1))
def chain_mean(key,u,n):
    """n exact joint samples of the hub chain: backward messages, then forward sampling"""
    w=jnp.stack([jnp.ones_like(u),jnp.exp(u)],-1); b=[jnp.ones_like(w[:,0])]
    for i in range(M-1,0,-1): v=(w[:,i]*b[-1])@W2; b.append(v/v.sum(-1,keepdims=True))
    b=b[::-1]; U=jax.random.uniform(key,(M,n,len(u))); q=w[:,0]*b[0]; y=(U[0]<(q[:,1]/q.sum(-1))).astype(jnp.int32); s=y
    for i in range(1,M): q=w[:,i]*b[i]; a=q[None]*W2[y]; y=(U[i]<a[...,1]/a.sum(-1)).astype(jnp.int32); s=s+y
    return s.mean(0)/M
def make(kind,n):
    def f(key,h,g,y,K,S):
        u=rw.log_R(h,g,c)
        if kind=="spin": P=chain_mean(key,u+f1,n) if n else rw.marginals(u+f1,1.25).mean(1)
        else:
            p=jax.nn.sigmoid(u+f0)
            if n: k=jnp.round(n*p.sum(1)+jnp.sqrt(n*(p*(1-p)).sum(1))*jax.random.normal(key,(len(h),))); p=jnp.clip(k/(n*M),.5/(n*M),1-.5/(n*M))
            else: p=p.mean(1)
            P=jnp.interp(jnp.log(p)-jnp.log1p(-p)-f0,lx,gx)
        a,b,t=jnp.tanh(h),jnp.tanh(g),np.tanh(rw.J); z=1+t*a*b; r=(P-y/8)[:,None]; return -jnp.concatenate([r*((a+t*b)/z-a),r*((b+t*a)/z-b)],1)
    return f
z=np.load(R/"payload_pilot.npz"); X,ban=z["X"].astype(np.float32),z["banned"]; rows=np.load(R/"pilot_rows.npy"); ev=Ev(X,np.load(R/"teacher_default.npz")["words"][rows].tolist()); T=None; last=0
if sys.argv[1]=="check":
    r=np.random.default_rng(0); u=jnp.asarray(r.normal(0,1,(4,M)).astype(np.float32))+f1; print(np.asarray(chain_mean(jax.random.key(0),u,40000)),np.asarray(rw.marginals(u,1.25).mean(1))); sys.exit()
for a in sys.argv[1:]:
    if time.time()-t0+last>225: print("not run",a); continue
    k,s=a.split(":"); kind="spin" if k[:4]=="spin" else "lut"; n=int(k[len(kind):] or 0); sim.EXACT[k]=make(kind,n); t1=time.time(); cf=dict(sim.DEF,s=1.2,lr=.8,pairs=4.67e6,update=k,seed=int(s)); T=T or sim.Teacher(X,ban,cf); T.cf=cf
    p,i=sim.train(T,cf,log=lambda *a,**k:0); o=ev.rep(a,cos(p)); last=time.time()-t1; print("     agreement",round((o["devT_m"]+o["devT_v"])/2,2),i["status"],f"{last:.0f}s",flush=True); open("res.jsonl","a").write(json.dumps(dict(arm=k,seed=int(s),**{q:float(v) for q,v in o.items() if q!="n"}))+"\n")
