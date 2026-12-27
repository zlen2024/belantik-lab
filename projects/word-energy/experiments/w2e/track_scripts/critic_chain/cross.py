import sys; sys.path[:0]=["."]
import chain as C, rw, jax, jax.numpy as jnp, numpy as np, json, time
o=np.load("../sgns_spin_v1/runs/data.npz"); d,n,doc=o["dev_pairs"],o["dev_neg"],(o["dev_doc"] if "dev_doc" in o.files else None); print(d.shape,n.shape,o.files,flush=True)
def f_(kind,K):
    def f(a,b):
        u=rw.log_R(a,b,3)
        if kind=="mean": return rw.marginals(u+rw.field_f(a.shape[1]//3,K),K).mean(1)
        if kind=="sum": return u.sum(1)          # no hub, no K: product of experts
        if kind=="all": return rw.logZ(u+rw.field_f(a.shape[1]//3,K),K)*0+u.sum(1)
    return jax.jit(f)
def win(e,f):
    e=jnp.asarray(e); s=f(e[0][d[:,0]],e[1][d[:,1]]); w=0
    for k in range(n.shape[1]): t=f(e[0][d[:,0]],e[1][n[:,k]]); w=w+np.asarray((s>t)+.5*(s==t))
    return w/n.shape[1]
files={(24,1):"sampled_D24_K1.0_J1.0_lr.4_s012",(24,0):"sampled_D24_K0.0_J1.0_lr.4_s012",(48,1):"sampled_D48_K1.0_J1.0_lr.28_s012",(48,0):"sampled_D48_K0.0_J1.0_lr.4_s012"}
for (D,Kt),nme in files.items():
    E=np.load(f"runs/many/{nme}.npz")["emb"]
    for name,f in (("read K=1",f_("mean",1.)),("read K=0",f_("mean",0.)),("sum logR",f_("sum",0))):
        g=[win(e,f).mean()-.5 for e in E]; print(f"D={D} train K={Kt} {name}: {np.mean(g):.4f}",np.round(g,4),flush=True)
