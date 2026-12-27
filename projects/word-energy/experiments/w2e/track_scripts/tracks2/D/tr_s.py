"""SURROGATE hub noise: P replaced by the mean of n exact joint draws of all hubs (FFBS); moments exact. Extra last field n.
"""
"""Exact own-hub-error training (or w2v). argv: jobs file; each line: topo D lr seed positives fitfrac. Resumable; stops after 225 s."""
import sys,time; t0=time.time(); sys.path[:0]=[__import__("os").path.dirname(__file__)]
from hub import *; import json,os
P=os.path.dirname(os.path.abspath(__file__)); OUT=P+"/sur.jsonl"; os.makedirs(P+"/emb",exist_ok=True)
z=np.load("../sgns_scale_v1/runs/data.npz"); FIT,noise=z["fit_pairs"],z["noise"]; V=1000; Bt=256
def draw_fn(t,M,n):
    if parse(t)[0]=="rigid": return lambda k,u: jnp.repeat(jax.random.binomial(k,n,jax.nn.sigmoid(u.sum(-1,keepdims=True)))/n,M,-1)
    W=width(t); S=np.array(list(itertools.product((-1.,1.),repeat=W))); m=M//W; A=np.zeros(len(S)); B=np.zeros((len(S),)*2)
    for i,j,K in edges(t,3*W):
        if i//W==1 and j//W==1: A+=K*S[:,i%W]*S[:,j%W]
        if i//W==1 and j//W==2: B+=K*S[:,i%W][:,None]*S[:,j%W][None]
    A=jnp.asarray(np.exp(A-A.max()),jnp.float32); B=jnp.asarray(np.exp(B-B.max()),jnp.float32); up=jnp.asarray(S>0,jnp.float32)
    def f(key,u):
        sh=u.shape; u=u.reshape(-1,m,W).transpose(1,0,2); N=u.shape[1]; l=u@up.T; w=jnp.exp(l-l.max(-1,keepdims=True))*A; nz=lambda x:x/x.sum(-1,keepdims=True)
        fw=lambda a,w:(lambda x:(x,x))(nz((a@B)*w)); a0=nz(w[0]); _,a=jax.lax.scan(fw,a0,w[1:]); a=jnp.concatenate([a0[None],a]); U=jax.random.uniform(key,(m,N,n))
        def pick(q,r): cs=jnp.cumsum(q,-1); return (r[...,None]*cs[...,-1:]>cs[...,:-1]).sum(-1)
        z=pick(a[-1][:,None],U[-1])
        def bk(z,x): a,r=x; z2=pick(a[:,None]*B.T[z],r); return z2,up[z2].mean(1)
        _,p=jax.lax.scan(bk,z,(a[:-1],U[:-1]),reverse=True); p=jnp.concatenate([p,up[z].mean(1)[None]]); return p.transpose(1,0,2).reshape(sh)
    return f
def seen(): return {json.loads(l)["job"] for l in open(OUT)} if os.path.exists(OUT) else set()
print("fit",len(FIT),"t%.0f"%(time.time()-t0),flush=True)
for job in [l.strip() for l in open(P+"/"+sys.argv[1]) if l.strip()]:
    if job in seen() or time.time()-t0>200: continue
    lock=P+"/emb/"+job.replace(":","_").replace(" ","-")+".lock"
    if os.path.exists(lock) and time.time()-os.path.getmtime(lock)<320: continue
    open(lock,"w").write("x")
    t,D,lr,s,pos,frac,nd=job.split(); nd=int(nd); D,s,pos=int(D),int(s),int(pos); lr=float(lr); fit=FIT if frac=="1" else FIT[:int(len(FIT)*float(frac))]
    steps=pos//Bt; r=np.random.default_rng([s,2]); po=fit[r.integers(0,len(fit),(steps,Bt))].astype(np.int32); ne=r.choice(V,(steps,Bt,5),p=noise).astype(np.int32)
    xs=np.concatenate([po[...,1:],ne],2); ws=po[...,0]; ls=(lr*(1-np.arange(steps)/steps).clip(1e-3)).astype(np.float32)
    p=tuple(jnp.asarray(q) for q in np.random.default_rng([s,1]).normal(0,.1,(2,V,D)).astype(np.float32)); lab=jnp.asarray(np.arange(6)==0,jnp.float32)[None,:,None]
    if t!="w2v": M=D//c; mf=draw_fn(t,M,nd); fl=base_f(t,M)
    def step(p,a):
        w,x,l,ky=a; h=p[0][w][:,None]; g=p[1][x]
        if t=="w2v": q=(jax.nn.sigmoid((h*g).sum(-1,keepdims=True)-np.log(5))-lab); dh,dg=(q*g).sum(1),q*h
        else:
            th,tg=jnp.tanh(h),jnp.tanh(g); y=TJ*th*tg; u=jnp.log1p(y).reshape(Bt,6,M,c).sum(-1)+fl; q=jnp.repeat(mf(ky,u)-lab,c,-1)/(1+y)*TJ
            dh=(q*tg).sum(1)*(1-th[:,0]**2); dg=q*th*(1-tg*tg)
        return (p[0].at[w].add(-l*dh),p[1].at[x.reshape(-1)].add(-l*dg.reshape(-1,D))),None
    keys=jax.random.split(jax.random.key(77+s),steps)
    ch=jax.jit(lambda p,a:jax.lax.scan(step,p,a)[0]); a=0; ck=lock[:-5]+"_ck.npz"; t1=time.time()
    if os.path.exists(ck): k=np.load(ck); a=int(k["a"]); p=tuple(jnp.asarray(q) for q in k["p"])
    while a<steps and time.time()-t0<240: b=min(a+100,steps); p=jax.block_until_ready(ch(p,(ws[a:b],xs[a:b],ls[a:b],keys[a:b]))); a=b
    e=np.stack([np.asarray(q) for q in p])
    if a<steps: np.savez(ck,a=a,p=e); print("checkpoint",job,a,steps); os.remove(lock); break
    S1,S2=score_all(e,t); G=dict(job=job,gain=gain(S1),gain_sum=gain(S2),sec=round(time.time()-t1)); np.save(lock[:-5]+".npy",e); open(OUT,"a").write(json.dumps(G)+"\n"); print(G,flush=True); os.remove(lock)
