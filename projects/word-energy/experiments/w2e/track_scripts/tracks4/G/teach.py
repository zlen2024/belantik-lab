from common import *
print("pairs",len(pairs),"dev occ",len(rows),"train occ",len(ctxs),"minor-sense share quantiles",np.round(np.quantile(frac.min(1),[.1,.5,.9]),2),"SD",round(SD,3),"t",round(time.time()-t0))
sel=np.arange(150)%2==0; sel=sel[np.unique(pw)]; q=unit(pool(XT,L_dev)); m=Mx[pw]; NN=neigh(200); c=XT[Cd]; dot=lambda a:np.einsum("nd,nkd->nk",a,c)
N=NN[:, :100]; print("recall of true-sense / minor-sense candidates in top-100 of the mixture", np.mean([len(set(N[i])&(set(nn[a])|set(nn[b])))/20 for i,(a,b) in enumerate(pairs)]), np.mean([len(set(N[i])&set(nn[p[int(np.argmin(frac[i]))]]))/10 for i,p in enumerate(pairs)]))
A=np.stack([XT[a] for a in s]); 
def go(n,sc): q_=per(sc); print(f"{n:44s} choose-half M {q_[sel].mean():.3f} | other half SENSE {q_[~sel,0].mean():.3f} TOPIC {q_[~sel,1].mean():.3f} M {q_[~sel].mean():.3f} | all SENSE {q_[:,0].mean():.3f} M {q_.mean():.3f}",flush=True)
go("mixture only",dot(m)); go("context only",dot(q))
for l in (.25,.5,1,2): go(f"T1 add lam={l}",dot(m+l*q))
lg=lambda x:-np.logaddexp(0,-x)
for b in (1,2): go(f"T2 AND product b={b}",lg((dot(m)/SD-b)/.7)+lg((dot(q)/SD-b)/.7))
for k in (30,60,100,200):
    for be in (.5,1,2,4):
        a=attn(pw,q,k,be,NN); go(f"T3 attention k={k} beta={be}",dot(a)) 
for l in (.5,1,2): go(f"T3+mix k=60 beta=2 lam={l}",dot(m+l*attn(pw,q,60,2,NN)))
a=attn(pw,q[perm],60,2,NN); go("T3 k=60 beta=2 SHUFFLED",dot(a)); go("ORACLE true vector",dot(A))
pca=refs.pca(XT[:].astype(np.float64),48,.5).astype(np.float32); pg=pool(pca,L_dev); mp=unit(np.stack([frac[i,0]*unit(pca[a])+frac[i,1]*unit(pca[b]) for i,(a,b) in enumerate(pairs)]))[pw]
for l in (.25,.5,1): go(f"PCA-48 gnews add lam={l}",np.einsum("nd,nkd->nk",mp+l*unit(pg),unit(pca[Cd])))
print("t",round(time.time()-t0))
