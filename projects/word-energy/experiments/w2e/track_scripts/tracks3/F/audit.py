"""DEV only (pipe.dev_set part dev). Frozen checkpoints, four host readouts."""
import numpy as np, jax, jax.numpy as jnp, json, big as G, rw
from pipe import dev_set
d,neg,doc=dev_set(5000,30000,5); R=G.H/"runs"; c=3
def f(kind,K):
    F=float(rw.field_f(16,K))
    def s(a,b):
        if kind=="dot": return (a*b).sum(1)
        if kind=="tanh": return (jnp.tanh(a)*jnp.tanh(b)).sum(1)
        l=rw.log_R(a,b,c)
        if kind=="sumlogR": return l.sum(1)
        return rw.marginals(l+F,float(kind[1:])).mean(1)
    return jax.jit(s)
def win(e,fn):
    h=e[0][d[:,0]]; s=np.asarray(fn(h,e[1][d[:,1]])); u=0
    for k in range(neg.shape[1]): t=np.asarray(fn(h,e[1][neg[:,k]])); u=u+(s>t)+.5*(s==t)
    return u/neg.shape[1]-.5
A={"w2v":[("w2v_D48_K1.0_J1.0_st0.1_p4792320_s012",n) for n in range(3)],"exact1.25":[("own_D48_K1.25_J1.0_st0.2_p4792320_s012",n) for n in range(3)],"exact0":[("own_D48_K0.0_J1.0_st0.28_p4792320_s012",n) for n in range(3)],
"THRML1.25":[(f"reads_D48_K1.25_J1.0_st-14.0_p4792320_s{s}",0) for s in range(3)],"THRML0":[(f"reads_D48_K0.0_J1.0_st-14.0_p4792320_s{s}",0) for s in range(3)]}
_,ix=np.unique(doc,return_inverse=True); K=ix.max()+1; B=np.random.default_rng(1).multinomial(K,np.ones(K)/K,2000).astype(float); keep={}
for a,L in A.items():
    for kind in ("dot","tanh","sumlogR","P0.0","P1.25"):
        if a=="w2v" and kind!="dot": continue
        fn=f(kind,float(kind[1:]) if kind[0]=="P" else 0.); g=[]; W=0
        for n,k in L:
            e=np.load(R/(n+".npz"))["emb"][k]; e=jnp.asarray(e,jnp.float32)*(2.**-14 if "reads" in n else 1); w=win(e,fn); g.append(w.mean()); W=W+w/3
        keep[a,kind]=np.bincount(ix,W,K); print(a,kind,round(np.mean(g),4),np.round(g,4),flush=True)
m=np.bincount(ix,minlength=K)
for x,y in ((("THRML1.25","P1.25"),("THRML0","P0.0")),(("THRML1.25","tanh"),("THRML0","tanh")),(("exact1.25","tanh"),("exact0","tanh"))):
    z=(B@(keep[x]-keep[y]))/(B@m); print(x,"-",y,np.round([(keep[x]-keep[y]).sum()/m.sum(),*np.percentile(z,(2.5,97.5))],4))
