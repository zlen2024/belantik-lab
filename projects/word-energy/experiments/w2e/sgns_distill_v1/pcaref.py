import distill as d, refs, numpy as np
Q=refs.load(5000,'dev')
for t in ('gnews','gnews+v3'):
    X,ok=d.rows(t,5000); X=X.astype(np.float32); T=d.unit(X-X[ok].mean(0))*ok[:,None]; print(t,'teacher',round(refs.gain(T,Q).mean(),4),flush=True)
    for D in (48,96):
        for p in (1.,.5,0.): E=refs.pca(X,D,p); f=d.fidelity(E,T); print(t,'PCA',D,p,round(refs.gain(E,Q).mean(),4),round(f[0],3),round(f[1],3),flush=True)
