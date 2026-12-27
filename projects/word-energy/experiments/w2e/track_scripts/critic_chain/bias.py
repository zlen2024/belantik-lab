import sys; sys.path[:0]=["."]
import chain as C, rw, jax, jax.numpy as jnp, numpy as np, time
D,sf,wf,R,seed=int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5]); M=D//3; N=384
nme={24:"sampled_D24_K1.0_J1.0_lr.4_s012",48:"sampled_D48_K1.0_J1.0_lr.28_s012"}[D]
e=np.load(f"runs/many/{nme}.npz")["emb"][seed]; o=np.load("../sgns_spin_v1/runs/data.npz"); dp,noise=o["dev_pairs"],o["noise"]; r=np.random.default_rng(3)
w,x=dp[r.integers(0,len(dp),N)].T.copy(); neg=r.random(N)<5/6; x[neg]=r.choice(1000,neg.sum(),p=noise); h,g=jnp.asarray(e[0][w]),jnp.asarray(e[1][x]); lab=jnp.asarray(~neg,jnp.float32)
ex=np.concatenate(rw.own_grad(1.,3)(None,h,g,lab),1); P=np.asarray(rw.marginals(rw.log_R(h,g,3)+rw.field_f(M,1.),1.))
m=lambda v:"%.4f±%.4f"%(np.mean(v),np.std(v,ddof=1)/len(v)**.5)
s=dict(C.SCHED,S_free=sf,warm_free=wf); f=jax.jit(C.sampled_own(1.,**s)); H=jax.jit(lambda k:C.hub_probs(k,M,1.,h,g,wf,sf)); t=time.time()
q=np.stack([np.concatenate(f(jax.random.key(a),h,g,lab),1) for a in range(R)]) if R else None
p=np.stack([np.asarray(H(jax.random.key(50+a))) for a in range(2*max(R,6))]); dP=p-P; Pc=P-P.mean()
print(f"D={D} seed={seed} free={sf} warm={wf} P mean {P.mean():.3f} sd {P.std():.3f} min/max {P.min():.3f}/{P.max():.3f}")
if R: print("  grad slope",m((q*ex).sum((1,2))/(ex**2).sum()),"noise/signal %.3f"%(((q-ex)**2).mean()/(ex**2).mean())**.5)
print("  P bias",m(dP.mean((1,2))),"slope P",m((dP*Pc).sum((1,2))/(Pc**2).sum()+1),"P noise sd %.4f"%dP.std())
n=len(dP); cross=((dP.sum(0)**2-(dP**2).sum(0))/(n*(n-1))); pm=cross.mean(1); print("  mean squared bias (cross-rep) %.2e ± %.1e"%(pm.mean(),pm.std()/N**.5),"n_eff per run %.1f"%((P*(1-P)).mean()/(dP**2).mean()),"sec %.0f"%(time.time()-t),flush=True)
