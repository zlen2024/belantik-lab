"""Real spin-sampled training (own two-colour Gibbs, same graph and schedule as protocol), D=8, K=.5, OLD DEV. args: lr seed samples_clamp seconds_limit"""
import sys,time,json,d_tau as T,a_train as A,jax,jax.numpy as jnp,numpy as np,rw
lr,seed,Sc,lim=float(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),float(sys.argv[4]); D,M=8,2
w,x=A.data(seed); lab=A.label; lrs=jnp.asarray(lr*(1-np.arange(A.steps)/A.steps).clip(1e-3),jnp.float32); keys=jax.random.split(jax.random.key(1000+seed,impl="rbg"),A.steps)
def step(p,q):
    w,x,lr,k=q; h,g=p[0][w],p[1][x]; k=jax.random.split(k,3)
    dl=T.mean_spins(k[0],h,g,1,16,Sc)[:,:2*D]-T.mean_spins(k[1],h,g,-1,16,Sc)[:,:2*D]; r=((T.mean_spins(k[2],h,g,0,32,32)[:,5*D:5*D+M]+1)/2).mean(1)-lab
    return (p[0].at[w].add(-lr*r[:,None]*dl[:,:D]),p[1].at[x].add(-lr*r[:,None]*dl[:,D:])),None
f=jax.jit(lambda p,q:jax.lax.scan(step,p,q)[0]); p=tuple(jnp.asarray(v,jnp.float32) for v in np.random.default_rng([seed,1]).normal(0,.1,(2,1000,D)))
sc=jax.jit(lambda h,g:rw.readout(h,g,.5,4)); t=time.time(); n=71
for a in range(0,A.steps,n):
    p=jax.block_until_ready(f(p,(w[a:a+n],x[a:a+n],lrs[a:a+n],keys[a:a+n])))
    if a==n: print("est s",round((time.time()-t)/2*A.steps/n),flush=True)
    if time.time()-t>lim: print("stopped at",a+n,flush=True); break
print(json.dumps(dict(lr=lr,seed=seed,Sc=Sc,steps=min(a+n,A.steps),gain=A.auc(sc,p),h_rms=float((p[0]**2).mean()**.5),sec=round(time.time()-t))),flush=True)
