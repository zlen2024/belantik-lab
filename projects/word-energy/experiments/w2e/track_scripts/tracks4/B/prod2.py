"""increments of the plan's section 4 with big.py's own hub_reads and clamped counts, all chains independent.  M K ctx mult warm gap reps S [sharedkey]"""
from lib import *; a=sys.argv; M,K,ctx,mult,warm,gap,reps,S=int(a[1]),float(a[2]),float(a[3]),float(a[4]),int(a[5]),int(a[6]),int(a[7]),int(a[8]); shared=len(a)>9; t0=time.time(); rw.field_f(M,K); big.WARM[K]=warm; big.GAP[K]=gap
N=512; ph=("pos","neg","null") if M==32 else ("pos","neg"); h,g=data(N,4,ctx,M,mult); D=48*(M//16); hh=np.concatenate([h]*len(ph)); gg=np.concatenate([g[p] for p in ph]); P_,d_=exact(hh,gg,K); cut=lambda x: x.reshape(len(ph),N,-1)
Pe,de=cut(P_),cut(d_)[...,:D]; rp=lambda x: np.repeat(x,c,-1); ev=rp(np.arange(M)%2==0)&(M==32); W_=("even","odd") if M==32 else ("all",)
def one(key):
    k=jax.random.split(key,3) if not shared else [key]*3
    n=big.hub_reads(k[2],M,K,jnp.asarray(hh),jnp.asarray(gg)); d=F.clamped_moments(k[0],jnp.asarray(hh),jnp.asarray(gg),True,32,S)-F.clamped_moments(k[1],jnp.asarray(hh),jnp.asarray(gg),False,0,S); return n,d
Gx=rp(Pe)*de; T={"contrast":Gx[0]-Gx[1]}; T.update({"gradS":Gx[0]-np.where(ev,Gx[2],0)} if M==32 else {}); acc={k:[] for k in T}; acc["shared_d"]=[]; ns=[];ds=[]
with eng.patched(True,True):
    f=jax.jit(one)
    for r in range(reps):
        n,d=f(jax.random.key(100+r)); n=cut(np.asarray(n)/8.).astype(np.float32); d=cut(np.asarray(d))[...,:D]; ns.append(n); ds.append(d); G=rp(n)*d; acc["contrast"].append(G[0]-G[1])
        if M==32: acc["gradS"].append(G[0]-np.where(ev,G[2],0)); acc["shared_d"].append(np.where(ev,(rp(n[0])-rp(n[1]))*d[0],G[0]-G[1]))
        if r==0: c0,w0=time.process_time(),time.time()
        if time.time()-t0>200: break
c1,w1=time.process_time(),time.time(); ns,ds=np.array(ns),np.array(ds); R=len(ns); fl=lambda x,k: x.transpose(1,0,2).reshape(N,-1)
out=dict(kind="prod",M=M,K=K,ctx=ctx,mult=mult,warm=warm,gap=gap,S=S,reps=R,N=N,sharedkey=shared,hub_slope=slope(fl(Pe,M),fl(ns.mean(0),M)),hub_bias=float((ns.mean(0)-Pe).mean()),hub_corr1=corr(Pe,ns[0]),d_slope=slope(fl(de,D),fl(ds.mean(0),D)),d_corr1=corr(de,ds[0]))
if M==32: dn=Pe[0]-Pe[1]; m=ns.mean(0); out["contextHub_dP_sd"]=float(dn[:,::2].std()); out["contextHub_dP_slope"]=slope(dn[:,::2],(m[0]-m[1])[:,::2]); out["candHub_dP_slope"]=slope(dn[:,1::2],(m[0]-m[1])[:,1::2])
# independence: covariance over repeats of the two factors; pooled z over words
dn_=rp(ns-ns.mean(0)); dd=ds-ds.mean(0); cv=(dn_*dd).sum(0)/(R-1); out["cov_corr"]=float(cv.mean()/np.sqrt((dn_**2).mean()*(dd**2).mean())); u=cv.mean((0,2)); out["cov_z"]=float(u.mean()/(u.std()/N**.5)); u=(cv*np.sign(de)).mean((0,2)); out["cov_z_signed"]=float(u.mean()/(u.std()/N**.5))
u=((ns[:,0]-ns[:,0].mean(0))*(ns[:,1]-ns[:,1].mean(0))).sum(0)/(R-1); s_=u.mean(1); out["cov_phases_z"]=float(s_.mean()/(s_.std()/N**.5))
for nm,A in acc.items():
    if not A: continue
    A=np.array(A); X=T["gradS" if nm=="gradS" else "contrast"]; m=A.mean(0)
    for part in W_:
        q=(ev if part=="even" else ~ev) if M==32 else slice(None); x,y=X[:,q],m[:,q]; out[f"{nm}_{part}"]=dict(slope=slope(x,y),corr1=corr(x,A[0][:,q]),corrR=corr(x,y),sd=float(x.std()),noise1=float((A[:,:,q]-m[:,q]).std()*(R/(R-1))**.5),bias=float((y-x).mean()))
if M==32:   # the word field is written twice: host adds the two copies
    two=lambda x: x.reshape(*x.shape[:-1],16,2,c).sum(-2).reshape(*x.shape[:-1],48); A=two(np.array(acc["contrast"])); x=two(T["contrast"]); y=A.mean(0); out["word_total"]=dict(slope=slope(x,y),corr1=corr(x,A[0]),corrR=corr(x,y),noise1=float((A-y).std()),sd=float(x.std()))
    # margin gate: update only if mean candidate-hub read(+) - read(-) < .1.  gate from the SAME reads vs from an independent repeat
    # each repeat is regressed on (its own gate) x (exact contrast); averaging the gate over repeats first would correlate x with the noise of y
    gt=lambda n: ((n[:,0]-n[:,1])[:,:,1::2].mean(-1)<.1)[...,None]; A=np.array(acc["contrast"]); g0=gt(ns)
    for nm,G_ in (("indep",np.roll(g0,1,0)),("same",g0)):
        for part,q in (("even",ev),("odd",~ev)): out[f"gate_{nm}_{part}"]=slope(fl((G_*T["contrast"][None])[...,q],int(q.sum())),fl((G_*A)[...,q],int(q.sum())))
    out["gate_open"]=float(g0.mean())
out.update(cpu_s_per_rep=(c1-c0)/max(R-1,1),wall_s_per_rep=(w1-w0)/max(R-1,1),chains=len(hh)); out["seconds"]=time.time()-t0; print(json.dumps(out),flush=True); open(HERE/"prod2.jsonl","a").write(json.dumps(out)+"\n")
