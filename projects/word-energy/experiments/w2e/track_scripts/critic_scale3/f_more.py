"""(1) K swap at D = 32. (2) OLD-DEV gain when the score itself is read from hub spins (free phase), sampled D = 8 embedding."""
from common import *
q=lambda *a,**k:None
e=np.load(HERE.parent/"tracks/M/modal_out/D8_1798221701.npz")["emb"][3]; n=8000; a,b,nb=DP[:n,0],DP[:n,1],DN[:n,:4]
ex=lambda c:np.asarray(rw.readout(jnp.asarray(e[0][a]),jnp.asarray(e[1][c]),.5,4)); auc=lambda p,N:np.mean([((p>x)+.5*(p==x)).mean() for x in N])-.5
print("exact score",round(auc(ex(b),[ex(nb[:,k]) for k in range(4)]),4),flush=True)
for S in (128,1024):
    H=jax.jit(lambda k,h,g:F.free_hub_mean(k,4,3,2,.5,h,g,64,S)); sm=lambda i,c:np.asarray(H(jax.random.key(i),jnp.asarray(e[0][a]),jnp.asarray(e[1][c])))
    print("hub count, samples",S,round(auc(sm(0,b),[sm(k+1,nb[:,k]) for k in range(4)]),4),flush=True)
for K in (.5,0.):
    t=time.time(); x,_=TM.train_many(FIT,NOISE,[(s,.28) for s in range(3)],32,"wheel",K=K,log=q); print("D32 lr.28 train K",K,{f"read K{k}":[round(gain(y,K=k),4) for y in x] for k in (.5,0.)},round(time.time()-t),flush=True)
