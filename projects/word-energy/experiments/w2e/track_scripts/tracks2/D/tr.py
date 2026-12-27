"""Exact own-hub-error training (or w2v). argv: jobs file; each line: topo D lr seed positives fitfrac. Resumable; stops after 225 s."""
import sys,time; t0=time.time(); sys.path[:0]=[__import__("os").path.dirname(__file__)]
from hub import *; import json,os
P=os.path.dirname(os.path.abspath(__file__)); OUT=P+"/res.jsonl"; os.makedirs(P+"/emb",exist_ok=True)
z=np.load("../sgns_scale_v1/runs/data.npz"); FIT,noise=z["fit_pairs"],z["noise"]; V=1000; Bt=256
def seen(): return {json.loads(l)["job"] for l in open(OUT)} if os.path.exists(OUT) else set()
print("fit",len(FIT),"t%.0f"%(time.time()-t0),flush=True)
for job in [l.strip() for l in open(P+"/"+sys.argv[1]) if l.strip()]:
    if job in seen() or time.time()-t0>200: continue
    lock=P+"/emb/"+job.replace(":","_").replace(" ","-")+".lock"
    if os.path.exists(lock) and time.time()-os.path.getmtime(lock)<320: continue
    open(lock,"w").write("x")
    t,D,lr,s,pos,frac=job.split(); D,s,pos=int(D),int(s),int(pos); lr=float(lr); fit=FIT if frac=="1" else FIT[:int(len(FIT)*float(frac))]
    steps=pos//Bt; r=np.random.default_rng([s,2]); po=fit[r.integers(0,len(fit),(steps,Bt))].astype(np.int32); ne=r.choice(V,(steps,Bt,5),p=noise).astype(np.int32)
    xs=np.concatenate([po[...,1:],ne],2); ws=po[...,0]; ls=(lr*(1-np.arange(steps)/steps).clip(1e-3)).astype(np.float32)
    p=tuple(jnp.asarray(q) for q in np.random.default_rng([s,1]).normal(0,.1,(2,V,D)).astype(np.float32)); lab=jnp.asarray(np.arange(6)==0,jnp.float32)[None,:,None]
    if t!="w2v": M=D//c; mf=marg_fn(t,M); fl=base_f(t,M)
    def step(p,a):
        w,x,l=a; h=p[0][w][:,None]; g=p[1][x]
        if t=="w2v": q=(jax.nn.sigmoid((h*g).sum(-1,keepdims=True)-np.log(5))-lab); dh,dg=(q*g).sum(1),q*h
        else:
            th,tg=jnp.tanh(h),jnp.tanh(g); y=TJ*th*tg; u=jnp.log1p(y).reshape(Bt,6,M,c).sum(-1)+fl; q=jnp.repeat(mf(u)-lab,c,-1)/(1+y)*TJ
            dh=(q*tg).sum(1)*(1-th[:,0]**2); dg=q*th*(1-tg*tg)
        return (p[0].at[w].add(-l*dh),p[1].at[x.reshape(-1)].add(-l*dg.reshape(-1,D))),None
    ch=jax.jit(lambda p,a:jax.lax.scan(step,p,a)[0]); a=0; ck=lock[:-5]+"_ck.npz"; t1=time.time()
    if os.path.exists(ck): k=np.load(ck); a=int(k["a"]); p=tuple(jnp.asarray(q) for q in k["p"])
    while a<steps and time.time()-t0<240: b=min(a+100,steps); p=jax.block_until_ready(ch(p,(ws[a:b],xs[a:b],ls[a:b]))); a=b
    e=np.stack([np.asarray(q) for q in p])
    if a<steps: np.savez(ck,a=a,p=e); print("checkpoint",job,a,steps); os.remove(lock); break
    S1,S2=score_all(e,t); G=dict(job=job,gain=gain(S1),gain_sum=gain(S2),sec=round(time.time()-t1)); np.save(lock[:-5]+".npy",e); open(OUT,"a").write(json.dumps(G)+"\n"); print(G,flush=True); os.remove(lock)
