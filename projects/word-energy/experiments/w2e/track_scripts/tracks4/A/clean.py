# same training code (lib.py), data replaced by Track C's DEV panel. Identities are used in ev()/blocks_c only.
import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import lib; from lib import *; sys.path.insert(0,str(P/".tmp/tracks4/C")); from load import dev,metrics
D=dev(); NP=100
def comp(c,n=16): c=c.astype(int); u=(c<V)&(c>=100); u&=ok[np.where(u,c,0)]; x=np.where(u,c,-1); return np.take_along_axis(x,np.argsort(x<0,1,kind="stable"),1).astype(np.int16)
tr=comp(D["tr"]["ctx"]); p=D["tr"]["pair"]; occ_=np.full((NP,2000,16),-1,np.int16); n_=np.zeros(NP,int)
for j in range(NP): i=np.flatnonzero(p==j)[:2000]; occ_[j,:len(i)]=tr[i]; n_[j]=len(i)
assert (occ_[:,:,0][np.arange(2000)[None]<n_[:,None]]>=0).all()
lib.occ=occ_; lib.nocc=n_; lib.NP=NP; lib.show=lambda *a,**k:None
ec=comp(D["ev"]["ctx"]).astype(int); ep=D["ev"]["pair"].astype(int); K_=D["key"]; cand=np.c_[K_["cand"],K_["orig"]].astype(int); pm=np.random.default_rng(1).permutation(len(ep)); side=K_["side"]; orig=K_["orig"].astype(int)
AB=np.array([[orig[(ep==j)&(side==0)][0][0],orig[(ep==j)&(side==1)][0][0]] for j in range(NP)])
nA,nB=[np.stack([K_["cand"][(ep==j)&(side==q)][0][:10] for j in range(NP)]).astype(int) for q in (0,1)]
_c={}
def sc(H,E,F=S_lad,K=1.25,cs=3.,ctx="true"):
    k=(F.__name__,K)
    if k not in _c: _c[k]=jax.jit(lambda h,g,v:F(h,g,v,K))
    g=cs*pool(E,ec); g={"true":g,"shuf":g[pm],"none":0*g,"swap":g}[ctx]; h=H[(ep+37)%NP if ctx=="swap" else ep]
    return np.concatenate([np.asarray(_c[k](h[i:i+800,None],g[i:i+800,None],E[cand[i:i+800]])) for i in range(0,len(ep),800)])
def blocks_c(H,E):
    L=lambda ix: np.asarray(rw.log_R(jnp.asarray(H[:,None]),jnp.asarray(E[ix]),3)).mean(1); d=L(nA)-L(nB); ad=abs(d).sum(1); pa=np.maximum(d,0).sum(1)/ad; sg=np.sign(d); q=(sg>0).mean(1); ex=((q*q+(1-q)**2)*16-1)/15
    c=np.cumsum(d,1)[:,:-1]; cut=np.max(abs(2*c-d.sum(1,keepdims=True)),1)/ad; return dict(strength=float(abs(d).mean()),balance=float((1-abs(2*pa-1)).mean()),adj=float(((sg[:,1:]==sg[:,:-1]).mean(1)-ex).mean()),cut=float(cut.mean()))
def ev(name,H,E,F=S_lad,K=1.25,ctx=("true","shuf","none","swap"),cs=3.):
    R={}
    for c in ctx: s_=sc(H,E,F,K,cs,c); R[c]=metrics(D,s_[:,:30],orig=s_[:,30:])
    b=blocks_c(H,E); print(f"{name:30s} "+" | ".join(f"{c} S {r['SENSE'][0]:.3f} T {r['TOPIC'][0]:.3f} M {r['M'][0]:.3f} AB {r['AB'][0]:.3f}" for c,r in R.items())+"  "+" ".join(f"{k} {v:.3f}" for k,v in b.items())+f"  {time.time()-t0:.0f}s",flush=True); return R,b
def diff(a,b,k): x=a[k+"_pairs"]-b[k+"_pairs"]; g=np.random.default_rng(0).integers(0,NP,(4000,NP)); q=np.quantile(x[g].mean(1),(.025,.975)); return f"{x.mean():+.3f} [{q[0]:+.3f},{q[1]:+.3f}]"
handc=lambda E:np.where(mask,E[AB[:,0]],E[AB[:,1]]); avgc=lambda E:(E[AB[:,0]]+E[AB[:,1]])/2
