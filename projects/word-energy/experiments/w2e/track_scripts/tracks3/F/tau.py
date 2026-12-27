"""What does the starting idea's positive distribution look like, and what is the noise/bias of a Bernoulli label? No training."""
import numpy as np
Z=np.load("../sgns_distill_v1/runs/teacher.npz"); V=5000; X=Z["gnews"][:V].astype(np.float32); ok=Z["gnews_ok"][:V]; X/=np.maximum(np.linalg.norm(X,axis=1,keepdims=True),1e-9); m=X[ok].mean(0); C=(X-m); C/=np.maximum(np.linalg.norm(C,axis=1,keepdims=True),1e-9); S=C@C.T; np.fill_diagonal(S,-9); S[:,~ok]=-9; S=S[ok]
for tau in (.05,.1,.2):
    p=np.exp((S-S.max(1,keepdims=True))/tau); p/=p.sum(1,keepdims=True); H=-(p*np.log(np.maximum(p,1e-30))).sum(1); top=-np.sort(-p,1); q=p.mean(0); h=np.sort(q)[::-1]
    # rank of the optimal SGNS target log p(v|w)/q(v): how much of it PCA of S already spans
    print("tau",tau,"effective neighbours",round(float(np.exp(np.median(H))),1),"mass top10",round(float(top[:,:10].sum(1).mean()),3),"hubness: max marginal/mean",round(float(h[0]/q.mean()),1))
    if tau in (.1,): 
        L=np.log(p+1e-30)-np.log(q); 
        i=np.random.default_rng(0).integers(0,len(S),200000); j=np.random.default_rng(1).integers(0,V,200000); k=S[i,j]>-5; print("  corr(optimal score log p/q, teacher cosine):",round(float(np.corrcoef(L[i[k],j[k]],S[i[k],j[k]])[0,1]),3))
