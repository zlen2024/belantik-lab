"""Exact-gradient mechanism control, FIT + OLD v1 DEV. argv: D rule lr. rule: own1 | scr1 (neighbour evidence from another pair) | pool0 | pool1 | own0"""
import sys; sys.path[:0]=["."]
import chain as C, rw, jax, jax.numpy as jnp, numpy as np, time
D,rule,lr=int(sys.argv[1]),sys.argv[2],float(sys.argv[3]); M=D//3; K=float(rule[-1]); t=time.time()
def scr(K,c):
    def f(key,h,g,label):
        u,vjp=jax.vjp(lambda h,g:rw.log_R(h,g,c),h,g); v=u+rw.field_f(M,K); q=v[jax.random.permutation(key,len(v))]
        P=jnp.stack([rw.marginals(q.at[:,b].set(v[:,b]),K)[:,b] for b in range(M)],1); return vjp((P-label[:,None]).astype(u.dtype))
    return f
orig=rw.own_grad
if rule[:3]=="scr": rw.own_grad=scr
if rule[:4]=="pool": rw.own_grad=rw.pooled_grad
z=np.load("../sgns_scale_v1/runs/data.npz"); E=C.train(z["fit_pairs"],z["noise"],[(s,lr) for s in range(3)],D,"own",K=K,log=lambda *a,**k:0)[0]; tt=time.time()-t
o=np.load("../sgns_spin_v1/runs/data.npz"); d,n=o["dev_pairs"],o["dev_neg"]; f=jax.jit(lambda a,b:rw.marginals(rw.log_R(a,b,3)+rw.field_f(M,K),K).mean(1)); G=[]
for e in E:
    e=jnp.asarray(e); s=f(e[0][d[:,0]],e[1][d[:,1]]); G.append(np.mean([float(((s>q)+.5*(s==q)).mean()) for q in (f(e[0][d[:,0]],e[1][n[:,k]]) for k in range(20))])-.5)
np.save(f"../../../.tmp/critic_chain/{rule}_D{D}_{lr}.npy",E); print(D,rule,lr,"gain %.4f"%np.mean(G),np.round(G,4),"train s %.0f total %.0f"%(tt,time.time()-t),flush=True)
