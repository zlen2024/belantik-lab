import sys,json,time; from pathlib import Path; t0=time.time()
P=Path(__file__).resolve().parents[3]; O=Path(__file__).resolve().parent; W=P/"experiments/w2e"; sys.path[:0]=[str(W/"landscape_v1")]
from landscape import *; import optax
jax.config.update("jax_enable_x64",False)
Z=np.load(O/"data.npz"); pr,s,o,Cd,dl,occ,nocc,cnt,ok=[Z[k] for k in ("pairs","s","o","Cd","dl","occ","n","cnt","ok")]; NP=len(pr); V=5000
def table(seed):
    E=np.load(W/f"sgns_distill_v1/runs/final_reads_K1.25_J1.0_gnews+v3_s{seed}.npy").astype(np.float32); return E*(2.**-13 if abs(E).max()>50 else 1)
idf=np.log(cnt.sum()/cnt).astype(np.float32); noise=(cnt.astype(float)**.75)*ok; noise[:100]=0; ncdf=jnp.asarray(np.cumsum(noise)/noise.sum(),jnp.float32)
pw=np.zeros(V,int); pw[pr[:,0]]=np.arange(NP); pw[pr[:,1]]=np.arange(NP); g_=pw[s]; isA=s==pr[g_,0]
fL,fS={k:rw.field_f(32,k) for k in (0.,.3,.6,.9,1.25)},{k:rw.field_f(16,k) for k in (0.,1.25)}
def S_lad(h,g,v,K):  # word h, context field g (already scaled), candidate field v
    a=rw.log_R(h,g,3); b=rw.log_R(h,v,3); a,b=jnp.broadcast_arrays(a,b); f=fL[K]; u=lambda x: jnp.stack([a,x],-1).reshape(*a.shape[:-1],32)+f
    return rw.logZ(u(b),K)-rw.logZ(u(jnp.zeros_like(b)),K)
def S_sh(h,g,v,K):
    a=rw.log_R(h,g,3); b=rw.log_R(h,v,3); a,b=jnp.broadcast_arrays(a,b); f=fS[K]; return rw.logZ(a+b+f,K)-rw.logZ(a+f,K)
TJ=float(np.tanh(rw.J))
from functools import partial
def fb(u,K,f):   # u (M,...) log R; returns log Z and hub marginals P(y=+1): exact version of the THRML hub counts
    e=float(np.exp(-2*K)); w=jnp.exp(u+f); M=len(u)
    def fw(c,x): a,b=c; n=(a+e*b,(e*a+b)*x); return n,n
    def bw(c,x): a,b=c; n=(a+e*b*x,e*a+b*x); return n,n
    i=(jnp.ones_like(w[0]),w[0]); (za,zb),(A,B)=jax.lax.scan(fw,i,w[1:]); A=jnp.concatenate([i[0][None],A]); B=jnp.concatenate([i[1][None],B])
    j=(jnp.ones_like(w[0]),jnp.ones_like(w[0])); _,(a,b)=jax.lax.scan(bw,j,w[1:],reverse=True); a=jnp.concatenate([a,j[0][None]]); b=jnp.concatenate([b,j[1][None]]); z=za+zb
    return jnp.log(z),B*b/z
@partial(jax.custom_vjp,nondiff_argnums=(1,2))
def lz(u,K,f): return fb(u,K,f)[0]
lz.defvjp(lambda u,K,f:fb(u,K,f),lambda K,f,m,ct:(m*ct,))
def lR(h,tg): x=jnp.log1p(TJ*jnp.tanh(h)*tg); return jnp.moveaxis(x.reshape(*x.shape[:-1],x.shape[-1]//3,3).sum(-1),-1,0)
def D_lad(h,g,vs,K):  # log Z with v; the no-v term is dropped (it cancels between v+ and v-)
    a=lR(h,jnp.tanh(g)); return [lz(jnp.stack([a,lR(h,jnp.tanh(v))],1).reshape(32,*a.shape[1:]),K,fL[K]) for v in vs]
def D_sh(h,g,vs,K):
    a=lR(h,jnp.tanh(g)); return [lz(a+lR(h,jnp.tanh(v)),K,fS[K]) for v in vs]
FAST={"S_lad":D_lad,"S_sh":D_sh}
def pool(T,l): m=l>=0; w=np.where(m,idf[l],0); return ((w[...,None]*T[l]).sum(-2)/w.sum(-1)[...,None]).astype(np.float32)
perm=np.random.default_rng(1).permutation(len(s))
def auc(sc):
    g,b,c=sc[:,:10,None],sc[:,None,10:20],sc[:,None,20:]; A=((g>b)+.5*(g==b)).mean((1,2)); B=((g>c)+.5*(g==c)).mean((1,2)); u=np.arange(NP); m=lambda q:np.array([q[g_==i].mean() if (g_==i).any() else np.nan for i in u]); return m(A),m(B)
_j={}
def score(H,E,F=S_lad,K=1.25,cs=3.,ctx="true"):
    key=(F.__name__,K)
    if key not in _j: _j[key]=jax.jit(lambda h,g,v:F(h,g,v,K))
    g=cs*pool(E,dl); g={"true":g,"shuf":g[perm],"none":0*g}[ctx]; h=H[g_] if len(H)==NP else H
    return np.asarray(_j[key](h[:,None],g[:,None],E[Cd]))
sel=np.arange(NP)%2==0   # recipe choices use even pairs only; odd pairs are the report half
def summ(sc,half=None):
    a,b=auc(sc); m=np.isfinite(a)&(np.ones(NP,bool) if half is None else (sel if half=="sel" else ~sel)); return a[m].mean(),b[m].mean(),(a[m].mean()+b[m].mean())/2
def blocks(H,E):   # SCORING ONLY: wheel preference for neighbours of A minus neighbours of B
    A=np.zeros((NP,10),int); B=A.copy()
    for i in range(len(s)):
        (A if isA[i] else B)[g_[i]]=Cd[i,:10]; (B if isA[i] else A)[g_[i]]=Cd[i,10:20]
    L=lambda ix: np.asarray(rw.log_R(jnp.asarray(H[:,None]),jnp.asarray(E[ix]),3)).mean(1); d=L(A)-L(B); ad=abs(d).sum(1)
    pa=np.maximum(d,0).sum(1)/ad; bal=1-abs(2*pa-1); sg=np.sign(d); adj=(sg[:,1:]==sg[:,:-1]).mean(1); q=(sg>0).mean(1); ex=q*q+(1-q)**2   # adjacency agreement in excess of chance given the sign counts
    n=16; ex=(ex*n-1)/(n-1); k=np.arange(1,16); cs_=np.cumsum(d,1)[:,:-1]; tot=d.sum(1,keepdims=True); cut=np.max(abs(cs_-(tot-cs_)),1)/ad   # best single cut purity-like, 1 = two clean contiguous blocks
    return dict(strength=float(abs(d).mean()),balance=float(bal.mean()),adj=float((adj-ex).mean()),cut=float(cut.mean()))
def draw(key,Ej,B,opt):
    """unlabelled batch: (NP,B) cue pool g, target v+, negatives (half other occurrence of the same word, half noise)"""
    k=jax.random.split(key,8); n=jnp.asarray(nocc)[:,None]; j=jnp.arange(NP)[:,None]; L=opt["occ"]; I=jnp.asarray(idf)
    i1=(jax.random.uniform(k[0],(NP,B))*n).astype(int); l=L[j,i1].astype(int); m=l>=0
    t=jnp.argmax(jnp.where(m,jax.random.uniform(k[1],l.shape),-1),-1); vp=jnp.take_along_axis(l,t[...,None],-1)[...,0]
    P_=lambda l,m:((jnp.where(m,I[l],0)[...,None]*Ej[l]).sum(-2)/jnp.maximum(jnp.where(m,I[l],0).sum(-1),1e-6)[...,None])
    mc=m&(jnp.arange(16)!=t[...,None])&(l!=vp[...,None]); g=P_(l,mc)
    R=opt.get("far",1); i2=(jax.random.uniform(k[2],(R,NP,B))*n).astype(int); l2=L[j[None],i2].astype(int); m2=l2>=0
    if R>1:   # among R random other occurrences take the one whose context is least similar
        mu=opt["mu"][:,None]; c=lambda x:x/jnp.linalg.norm(x,axis=-1,keepdims=True); q=(c(P_(l2,m2)-mu)*c(g-mu)).sum(-1); b=jnp.argmin(q,0); tk=lambda x:jnp.take_along_axis(x,b[None,:,:,None],0)[0]; l2,m2=tk(l2),tk(m2)
    else: l2,m2=l2[0],m2[0]
    t2=jnp.argmax(jnp.where(m2,jax.random.uniform(k[3],l2.shape),-1),-1); vo=jnp.take_along_axis(l2,t2[...,None],-1)[...,0]
    vn=jnp.searchsorted(ncdf,jax.random.uniform(k[4],(NP,B)))
    g0=g
    if opt.get("shuffle"): g=jnp.take_along_axis(g,jax.random.permutation(k[5],B)[None,:,None],1)   # context of another occurrence of the SAME word
    vx=[]
    if opt.get("near"):   # "same topic, word absent": among R occurrences of OTHER pseudo-words take the one whose context is most similar to c
        R=opt["near"]; j3=jax.random.randint(k[6],(R,NP,B),1,NP); j3=(j3+j[None])%NP; i3=(jax.random.uniform(k[7],(R,NP,B))*jnp.asarray(nocc)[j3]).astype(int); l3=L[j3,i3].astype(int); m3=l3>=0
        mu=opt["mu0"]; c=lambda x:x/jnp.linalg.norm(x,axis=-1,keepdims=True); q=(c(P_(l3,m3)-mu)*c(g0-mu)).sum(-1); b=jnp.argmax(q,0); tk=lambda x:jnp.take_along_axis(x,b[None,:,:,None],0)[0]; l3,m3=tk(l3),tk(m3)
        t3=jnp.argmax(jnp.where(m3,jax.random.uniform(k[3],l3.shape),-1),-1); vx=[Ej[jnp.take_along_axis(l3,t3[...,None],-1)[...,0]]]
    return g,Ej[vp],Ej[vo],Ej[vn],vx
def train(E,seed=0,F=S_lad,K=1.25,cs=3.,B=64,steps=1500,lr=.03,beta=4.,margin=0.,sd=.5,clip=2.4,H0=None,wta=None,log=None,**opt):
    Ej=jnp.asarray(E); opt["occ"]=jnp.asarray(occ); opt["mu0"]=jnp.asarray(E[ok].mean(0)); opt["mu"]=jnp.asarray(pool(E,occ[:,:512].astype(int)*1).mean(1)) if opt.get("far",1)>1 else 0
    Ks=K if isinstance(K,(list,tuple)) else [K]; h=jnp.asarray(H0 if H0 is not None else np.random.default_rng(100+seed).normal(0,sd,(NP,48)),jnp.float32); tx=(optax.sgd if opt.pop("sgd",0) else optax.adam)(lr); st=tx.init(h); key=jax.random.PRNGKey(seed); wo=opt.pop("wo",.5)
    for K in Ks:
        def loss(h,key):
            g,vp,vo,vn,vx=draw(key,Ej,B,opt); g=cs*g; hh=h[:,None]
            if wta: hh=wta(hh,g,vp,key)
            sp,so,sn,*sx=FAST[F.__name__](hh,g,[vp,vo,vn]+vx,K); l=lambda x:jax.nn.softplus(beta*(margin-x))/beta
            return ((wo*l(sp-so)+(1-wo)*l(sp-sn)) if not sx else (wo*l(sp-so)+(1-wo)/2*l(sp-sn)+(1-wo)/2*l(sp-sx[0]))).mean(1).sum(), (sp-so).mean()
        @jax.jit
        def step(h,st,key):
            key,k=jax.random.split(key); (L,_a),G=jax.value_and_grad(loss,has_aux=True)(h,k); u,st=tx.update(G,st); return jnp.clip(h+u,-clip,clip),st,key,L/NP
        for i in range(steps//len(Ks)):
            h,st,key,L=step(h,st,key)
            if log and i%log==log-1: show(f"  K{K} step {i+1} loss {float(L):.4f}",np.asarray(h),E,F,K,cs,"sel")
    return np.asarray(h)
def show(name,H,E,F=S_lad,K=1.25,cs=3.,half="sel",ctl=False):
    r={c:summ(score(H,E,F,K,cs,c),half) for c in (("true","shuf","none") if ctl else ("true",))}; b=blocks(H,E) if len(H)==NP else {}
    print(f"{name:44s} "+" | ".join(f"{c} SENSE {x[0]:.3f} TOPIC {x[1]:.3f} M {x[2]:.3f}" for c,x in r.items())+"  "+" ".join(f"{k} {v:.3f}" for k,v in b.items())+f"  {time.time()-t0:.0f}s",flush=True); return r
mask=np.repeat(np.arange(16)<8,3); hand=lambda E:np.where(mask,E[pr[:,0]],E[pr[:,1]]); avg=lambda E:(E[pr[:,0]]+E[pr[:,1]])/2
