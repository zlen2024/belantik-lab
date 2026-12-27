"""Teacher and its PCA at D=48: DEV gain and fidelity to teacher (5,000 words). No human benchmark."""
import numpy as np
from pathlib import Path
from pipe import dev_set
from scipy.stats import spearmanr
Z=np.load("../sgns_distill_v1/runs/teacher.npz"); V=5000; d,neg,doc=dev_set(V,30000,5); r=np.random.default_rng(3); N=lambda x:x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-9)
def gain(S,ok):
    k=ok[d[:,0]]&ok[d[:,1]]&ok[neg].all(1); a,b,n=d[k,0],d[k,1],neg[k]; s=S(a,b); return np.mean([(s>S(a,n[:,j])).mean()+.5*(s==S(a,n[:,j])).mean() for j in range(5)])-.5,k.mean()
for t in ("gnews","v3","sgns300"):
    ok=Z[t+"_ok"][:V]; X=Z[t][:V].astype(np.float32); X=N(X); X[~ok]=0; X[ok]-=X[ok].mean(0); T=N(X); w=np.flatnonzero(ok); q=r.choice(w,500,replace=False); i,j=r.choice(w,(2,200000)); k=i!=j; i,j=i[k],j[k]
    CT=T[q]@T.T; CT[np.arange(500),q]=-9; CT[:,~ok]=-9; top=np.argsort(-CT,1)[:,:10]; y=(T[i]*T[j]).sum(1); g,cv=gain(lambda a,b:(T[a]*T[b]).sum(1),ok); print(t,"teacher full: DEV gain",round(g,4),"covered pairs",round(cv,3),"ok words",ok.sum())
    U,s,_=np.linalg.svd(T[ok],full_matrices=False); 
    for D in (48,96):
        P=np.zeros((V,D),np.float32); P[ok]=U[:,:D]*s[:D]; P=N(P); o=r.normal(size=(D,D)); o,_=np.linalg.qr(o); Fd=np.tanh((P@o).astype(np.float32)*.8*D**.5); 
        for nm,Y in (("PCA cosine",P),("PCA -> fields, tanh.tanh (what spins read)",Fd)):
            C=Y[q]@Y.T; C[np.arange(500),q]=-9; C[:,~ok]=-9; tp=np.argsort(-C,1)[:,:10]; rec=np.mean([len(set(a)&set(b))/10 for a,b in zip(top,tp)]); print("  ",D,nm,"DEV gain",round(gain(lambda a,b:(Y[a]*Y[b]).sum(1),ok)[0],4),"spearman to teacher",round(spearmanr(y,(Y[i]*Y[j]).sum(1))[0],3),"recall@10",round(rec,3),"var kept",round((s[:D]**2).sum()/(s**2).sum(),3),flush=True)
