"""Exact: zero-evidence correlation length, evidence sharing at trained embeddings. n_eff = mean_b sum_b' cov(b,b')/var(b): 1 = no sharing, M = one rigid hub."""
import sys,os; sys.path[:0]=[os.path.dirname(__file__)]
from hub import *; P=os.path.dirname(os.path.abspath(__file__))
print("transfer matrix, no evidence"); 
for K in (.5,.75,1.,1.25,1.5,2.,2.5,3.):
    f=base_f(f"chain:{K}",192); V=np.array([[np.exp(K+f),np.exp(-K)],[np.exp(-K+f),np.exp(K)]]); a=np.linalg.eigvals(V); l=min(abs(a))/max(abs(a)); l0=np.tanh(K); print(f"K={K} f={f:.3f} xi(f)={-1/np.log(l):.2f} n_eff={(1+l)/(1-l):.2f} | f=0 xi={-1/np.log(l0):.2f} n={(1+l0)/(1-l0):.1f}")
for l in open(P+"/"+sys.argv[1]):
    t,en=l.split(); e=np.load(P+"/emb/"+en+".npy"); D=e.shape[-1]; M=D//c; w,x,lab=pairs(96); u=rw.log_R(jnp.asarray(e[0][w]),jnp.asarray(e[1][x]),c); mf=marg_fn(t,M); fl=base_f(t,M)
    Jc=np.asarray(jax.vmap(jax.jacrev(lambda a:mf(a[None])[0]))(u+fl)); v=np.einsum("nbb->nb",Jc); n=Jc.sum(2); d=Jc.mean(0); Pm=np.asarray(mf(u+fl))
    prof=[round(float(np.mean([d[b,b+k] for b in range(M-k)])/np.mean(np.diag(d))),3) for k in range(0,min(M,13),2)]
    print(f"{t} {en} M={M} n_eff(ratio of means)={n.mean()/v.mean():.2f} pos {n[lab].mean()/v[lab].mean():.2f} neg {n[~lab].mean()/v[~lab].mean():.2f} | u sd {float(u.std()):.3f} sum u sd {float(u.sum(1).std()):.2f} P sd within pair {Pm.std(1).mean():.3f} meanP sd {Pm.mean(1).std():.3f} cov profile {prof}",flush=True)
