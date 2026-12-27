"""THRML check of fast.py vs exact on trained fields: slope, bias, noise, time per step."""
import sys, time, numpy as np, jax, jax.numpy as jnp
sys.path.insert(0,sys.argv[1]); import fast, rw
D,NP,R=int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]); K,c,L=.5,4,3; rw.field_f(D//c,K)
p=jnp.asarray(np.load(f"runs/arch_wheel_c4_K0.5_D{D}_lr0.4.npy"),jnp.float32); z=np.load("../sgns_spin_v1/runs/data.npz"); fit=z["fit_pairs"]; r=np.random.default_rng(11)
pos=fit[r.integers(0,len(fit),NP)]; neg=r.choice(1000,(NP,5),p=z["noise"]); w=jnp.asarray(np.repeat(pos[:,0],6)); x=jnp.asarray(np.concatenate([pos[:,1:],neg],1).ravel()); lab=jnp.tile(jnp.arange(6)==0,NP).astype(jnp.float32)
ex=np.concatenate(rw.pooled_grad(K,c)(None,p[0][w],p[1][x],lab),1); T=np.tanh(1.); th,tg=np.tanh(p[0][w]),np.tanh(p[1][x]); q=1+T*th*tg; on=np.concatenate([(th+T*tg)/q,(tg+T*th)/q],1)
def rep(name,f,ref):
    f=jax.jit(f); f(jax.random.key(0)).block_until_ready(); t=time.time(); o=np.stack([np.asarray(f(jax.random.key(1+i))) for i in range(R)]); t=(time.time()-t)/R
    m=o.mean(0); sl=[(q*ref).sum()/(ref**2).sum() for q in o]; v=o.var(0,ddof=1); print(f"D{D} {name:26s} slope {np.mean(sl):.4f} +- {np.std(sl)/R**.5:.4f} noise/signal {v.sum()/(ref**2).sum():.3f} rms z {np.sqrt(((m-ref)**2/(v/R+1e-9)).mean()):.3f} (expect {np.sqrt((R-1)/(R-3)):.3f}) s/step {t:.3f}",flush=True); return v
h,g=p[0][w],p[1][x]
v=rep("on direct S=64 warm 8",lambda k:fast.on_moments(k,h,g,8,64),on); print("  var*S*2/(1-m^2) =",(v*128).sum()/(1-on**2).sum())
rep("grad new 256/64,256,128",lambda k:jnp.concatenate(fast.grad(K,c,L)(k,p,w,x,lab),1),ex)
if D==8: rep("grad old 1024/512/128",lambda k:jnp.concatenate(rw.sampled_grad(K,c,L)(k,h,g,lab),1),ex)
rw.J=0.; f=jax.jit(lambda k:fast.on_moments(k,h,g,8,64)); m=np.mean([np.asarray(f(jax.random.key(i))) for i in range(R)],0); print("  J=0: rms(on-off)",np.sqrt(((m-np.concatenate([th,tg],1))**2).mean()),"signal rms at J=1",np.sqrt(((on-np.concatenate([th,tg],1))**2).mean()))
