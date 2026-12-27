from student import *
import json
E0=table(0); E0=E0-E0.mean(0); pca=refs.pca(XT.astype(np.float64),48,.5).astype(np.float32); f1=frac[pw][:,:1]; ids=np.array(pairs)[pw]; R={}
def add(n,sc): R[n]=show(n,sc)
c=XT[Cd]; e=lambda a,C_:np.einsum("nd,nkd->nk",a,C_)
add("teacher: mixture only",e(Mx[pw],c)); add("teacher: context only",e(qd,c))
for l in (.25,.5,1): add(f"teacher add lam={l}",e(Mx[pw]+l*qd,c))
for k in ("and","att"): add("TARGET "+k,target_panel(k))
sh=logit("and",Mx[pw],qd[perm],att_d,c); add("TARGET and, context shuffled",sh)
for n,T in (("spin table",E0),("PCA-48",pca)):
    u=unit(T); w=unit(f1*u[ids[:,0]]+(1-f1)*u[ids[:,1]]); G=unit(pool(T,L_dev))
    for l in (0,.25,.5,1): add(f"{n} mixture + {l} context",e(w+l*G,u[Cd]))
    p=np.log(1/(1+np.exp(-(e(w,u[Cd])/SD-2)/.7)))+np.log(1/(1+np.exp(-(e(G,u[Cd])/SD-1)/.7))); add(f"{n} host AND rule",p)
np.savez(OUT/"tg.npz",**{k:v for k,v in R.items()})
