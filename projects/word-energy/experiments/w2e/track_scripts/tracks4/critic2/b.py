import sys; sys.path.insert(0,r"C:/Users/MuhamadDanielHakimiB/Desktop/master/projects/word-energy/experiments/w2e/context_rows_v1")
from core import *; import core, rowarms
part=sys.argv[1]; P=Panel(part); sd=0; lab=P.clusters(sd); pid=P.pid; I=np.arange(len(pid)); rng=np.random.default_rng(1)
def ci(x,y=None):
    g=np.random.default_rng(0).integers(0,P.NP,(5000,P.NP)); return x.mean().round(3),np.percentile(x[g].mean(1),(2.5,97.5)).round(3)
if part=="test":
    base=np.mean([np.load(RUN/f"eval_test_s{i}.npz")["valley sampled K1.25|true"] for i in range(3)],0)
    Tr={}
    for tn,T in (("spin",table("reads",1.25,0)),("pca48",pca)):
        T=T-T.mean(0) if tn=="spin" else T; w1=n((T[P.pr[:,0]]+T[P.pr[:,1]])/2); c=n(T[P.cand[:,:20]]); cw=np.einsum("nd,nkd->nk",w1[pid],c); g=n(pool(T,P.CW)); cg=np.einsum("nd,nkd->nk",g,c)
        inw=(P.cand[:,:20,None]==P.CW[:,None]).any(2)
        # label-free centring per word: subtract mean context direction of that word's own training sentences
        Gt=n(pool(T,P.ctx)); mt=np.stack([Gt[P.pair==i].mean(0) for i in range(P.NP)]); cg2=np.einsum("nd,nkd->nk",g-mt[pid],c)
        for lam in (1,2,4,1e6):
            for nm_,q in (("raw",cg),("centred",cg2)):
                s=cw[:, :20]+lam*q if lam<1e5 else q; t=P.pm(s.argmax(1)<10); s2=np.where(inw,-99,s); t2=P.pm(s2.argmax(1)<10); print(tn,"add x",lam,nm_,"true",*ci(t),"valley-rival",*ci(base-t),"| window words removed",t2.mean().round(3),flush=True)
        # same valley score but only where no true candidate is inside the window handled in a.py
    # article level bootstrap for V2
    k=np.load(RUN/"test_eval_key_SCORE_ONLY.npz"); print("articles",len(np.unique(k["art"])),"rows",len(pid))
else:
    j=job(P,rowarms.targets(P,"rows",sd),sd); g=rw.own_grad
    def ex2(j,E,K,arm,lr):
        R=len(j["h"]); E=jnp.asarray(E); gg=rw.own_grad(K,C); rw.field_f(16,K); G=(lambda h,x,y:gg(None,h,x,y)[0]) if arm=="own" else (lambda h,x,y:d.exact_delta(h,x,y,K,True)[:,:48])
        @jax.jit
        def go(h,v,p,l):
            def st(h,a): vv,pp,ll=a; return h-ll*G(jnp.repeat(h,B_,0),E[vv.ravel()],pp.ravel()).reshape(R,B_,48).sum(1),None
            return jax.lax.scan(st,h,(v,p,l))[0]
        return np.asarray(go(jnp.asarray(j["h"],jnp.float32),j["v"],j["p"],jnp.asarray(np.clip(1-np.arange(STEPS)/STEPS,1e-2,1)*lr,jnp.float32))).reshape(P.NP,2,48)
    def v2(H2,E,K):
        E0=E; O={}; mE=E.mean(0); rn=np.linalg.norm(E[P.fit]-mE,axis=1).mean(); Gt=pool(E,P.ctx); mu=Gt.mean(0); cs=n(P.cm(Gt,lab)-mu)*rn; gx=lambda w:(n(pool(E,w)-mu)*rn).astype(np.float32); sg=np.sign(H2+1e-9); at=np.arctanh(sg*(1-1e-6)); dep=np.stack([[ev(H2[:,a],at[:,k],K) for k in (0,1)] for a in (0,1)]); b=np.zeros((2,P.NP))
        for _ in range(80): q=lse(dep+b[:,None]); b-=.5*(q-q.mean(0))
        ct=n(E)[P.cand[:,:20]]; nm=np.stack([np.einsum("nd,nkd->nk",n(sg)[pid,k],ct).argmax(1)<10 for k in (0,1)],1); sel=lambda g:(lambda l:l-lse(l))(np.stack([ev(cs[pid,k],2*g,K) for k in (0,1)])); rt=lambda w:nm[I,lse((sel(gx(w))+b[:,pid])[:,None]+dep[:,:,pid]).argmax(0)]
        return P.pm(rt(P.CW))-np.mean([P.pm(rt(P.CW[p])) for p in P.P5],0)
    for arm,tb,K,lrs in (("own","reads",1.25,(.4,.8,1.6)),("own","reads",0.,(.1,.2,.4,.8,1.6)),("hostavg","hostavg",0.,(.4,.8,1.6,3.2,6.4))):
        E=table(tb,K,0)
        for lr in lrs: H=ex2(j,E,K,arm,lr); print(arm,K,"lr",lr,*ci(v2(H,E,K)),"max",abs(H).max().round(2),flush=True)
    E=table("reads",1.25,0)
    for arm,lr in (("own",.4),("hostavg",1.6)): print("rows trained K=0",arm,"on the K=1.25 table, all read at K=0",*ci(v2(ex2(j,E,0.,arm,lr),E,0.)),flush=True)
