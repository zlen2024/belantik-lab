"""spin and hub definitions, tilt, Gibbs, on the DEV pseudo-word panel"""
import sys,time,json,itertools; from pathlib import Path; sys.path.insert(0,str(Path(__file__).parent)); from valley import *; import valley as v; from panel import *; import jax.numpy as jnp; t0=time.time()
p=panel(); n=len(p["s"]); G=3*pool(E,p["ctx"]); ctxs=dict(context=G,shuffled=G[p["perm"]],none=0*G); cand=p["cand"]; un=lambda x:x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-9); CE=un(E0[cand]); print("pairs",len(p["pairs"]),"occ",n)
u=np.random.default_rng(0).normal(-1,2,(50,32)); print("fixture logZ v rw.logZ, max diff of differences",abs((v.logZ(u,1.25)-v.logZ(u*0,1.25))-np.asarray(rw.logZ(jnp.asarray(u,jnp.float32),1.25)-rw.logZ(jnp.zeros((50,32)),1.25))).max())
def cat(q): return (np.einsum("n...d,nkd->n...k",un(q),CE)).argmax(-1)//10      # nearest candidate: 0 true sense, 1 other sense, 2 context-only word
def line(tag,c,empty=None):
    e=np.zeros(c.shape,bool) if empty is None else empty; T=np.where(e,0,c==0).astype(float); O=np.where(e,0,c==1).astype(float); f=lambda x:x.reshape(n,-1).mean(1); m,a,b=boot(f(T)-f(O),p["grp"]); print(f"  {tag:34s} true {f(T).mean():.3f} other {f(O).mean():.3f} context-only {f((c==2)&~e).mean():.3f} no name {e.mean():.3f} | true-other {m:+.3f} [{a:+.3f},{b:+.3f}]",flush=True); return f(T)-f(O)
T16=starts(16,48); TT=np.random.default_rng(7).choice([-1.,1.],(400,48)); Z=np.c_[np.ones(400),TT]; Q=np.linalg.qr(Z)[0]; Y64=starts(64,32)
def nontilt(dE): r=dE-(dE@Q)@Q.T; return (r**2).sum(1)/351/np.maximum(dE.var(1),1e-30)
for kind in sys.argv[1:]:
    h=fields(p,kind).astype(float); mu=E.mean(0); sg=np.where(h>0,1.,-1.); H={}
    for K in (1.25,0.):
        print(f"== {kind} fields K={K}  ({time.time()-t0:.0f}s)"); base=E_spin(h[:,None],ctxs["none"][:,None],TT[None],K); D={}
        for cn,g in ctxs.items():
            g=g.astype(float)
            if K==1.25 or cn=="context":
                e=descend_spin(h,g,T16,K); print(f" [{cn}] SPIN minima per occurrence max {max(len(np.unique(x,axis=0)) for x in e)}; minimum = sign(h_w) in {(e==sg[:,None]).all((1,2)).mean():.4f}")
                if cn=="context": line("spin: lowest minimum",cat(sg)); s=cat(sg)
            uu=u_of(h,g,np.zeros((n,16)),K); y=descend_hub(uu,Y64,K); gs=ground_hub(uu,K); k=np.array([len(np.unique(x,axis=0)) for x in y]); U=U_hub(uu[:,None],y,K); lo=y[np.arange(n),U.argmin(1)]
            print(f" [{cn}] HUB minima per occurrence mean {k.mean():.2f} (max {k.max()}, share with >1: {(k>1).mean():.3f}); descent finds true lowest in {(abs(U.min(1)-U_hub(uu,gs,K))<1e-9).mean():.3f}")
            eng=(y[...,1::2]>0).any(-1); Ue=np.where(eng,U,1e9); le=y[np.arange(n),Ue.argmin(1)]; oe=np.repeat(le[:,1::2]>0,3,-1); H["e",K,cn]=line("hub: lowest ENGAGED valley (post hoc)",cat((h-mu)*oe),~oe.any(1)); on=np.repeat(gs[:,1::2]>0,3,-1); H[K,cn]=(gs,line("hub: lowest valley",cat((h-mu)*on),~on.any(1))); on=np.repeat(y[...,1::2]>0,3,-1); H["s",K,cn]=line("hub: valley reached, 64 starts",cat((h-mu)[:,None]*on),~on.any(-1))
            if kind=="ORACLE": q=gs[:,1::2]>0; A=q[:,:8].sum(1)-q[:,8:].sum(1); A=np.where(p["isA"],A,-A); print(f"    lowest valley: true block has more wheels on {(A>0).mean():.3f}, fewer {(A<0).mean():.3f}, equal {(A==0).mean():.3f}; wheels on {q.sum(1).mean():.1f}/16")
            if cn!="none" and (K==1.25 or cn=="context"): dE=E_spin(h[:,None],g[:,None],TT[None],K)-base; D[cn]=dE; q=nontilt(dE) if K else np.zeros(1); print(f"    change of E(t) by context: sd {dE.std(1).mean():.4f} v sd of E(t) {base.std(1).mean():.4f}; NOT a tilt: median {np.median(q):.3f}, 90% {np.quantile(q,.9):.3f}; E(t) itself {np.median(nontilt(base)):.3f}; max|dE| {abs(dE).max():.2e}")
            if K==1.25:
                t,a=gibbs(h,g,K,160,16); ex=hub_p(uu,K)[:,1::2]; print(f"    Gibbs check: mean P(hub on) {a.mean():.4f} exact {ex.mean():.4f}, corr {np.corrcoef(a.ravel(),ex.ravel())[0,1]:.4f}"); H["g",cn]=line("Gibbs beta=1: nearest name of t",cat(t))
        if K==1.25:
            print("  paired context - shuffled: engaged %+.3f [%+.3f,%+.3f]"%boot(H["e",K,"context"]-H["e",K,"shuffled"],p["grp"]),"| starts %+.3f [%+.3f,%+.3f]"%boot(H["s",K,"context"]-H["s",K,"shuffled"],p["grp"]))
            print("  paired context - shuffled: hub lowest %+.3f [%+.3f,%+.3f]"%boot(H[K,"context"][1]-H[K,"shuffled"][1],p["grp"]),"| Gibbs %+.3f [%+.3f,%+.3f]"%boot(H["g","context"]-H["g","shuffled"],p["grp"]))
            print("  lowest hub valley differs from no-context:",(H[K,"context"][0]!=H[K,"none"][0]).any(1).mean())
    a=un(h-mu); 
    for cn in ("context","shuffled"): m=a+.25*un(ctxs[cn]/3-mu); print(" vector addition .25",cn,"spins of the minimum moved",(np.sign(m)!=np.sign(a)).sum(1).mean()); line("addition: minimum sign(w+.25c)",cat(np.sign(m)))
print("done",round(time.time()-t0))
