"""xoshiro lanes on the clamped and free phases: correlation between s/b and t/a replicas, across configs with identical fields, across steps, vs exact variance."""
from common import *
D,N,R=8,768,48; r=np.random.default_rng(0); h=jnp.asarray(r.normal(0,.7,(N,D)),jnp.float32); g=jnp.asarray(r.normal(0,.7,(N,D)),jnp.float32)
h=jnp.concatenate([h,h]); g=jnp.concatenate([g,g])          # two "configs" with the same embedding tiled in a batch
f=jnp.concatenate([h,g,g,h],1).T; E=[(i,2*D+i) for i in range(2*D)]
def one(k,on): return F.run(k,E if on else [],np.full(16 if on else 0,1.),[1]*16+[0]*16,f,32,256,set(range(32)),32,"xoshiro")
keys=jax.random.split(jax.random.key(1000),R)               # consecutive training-step keys
c=lambda a,b:(float((a*b).mean()/np.sqrt((a*a).mean()*(b*b).mean())),1/np.sqrt(a.size))
for on in (True,False):
    J=1. if on else 0.; m=2*np.asarray(jax.jit(jax.vmap(lambda k:one(k,on)))(keys),float)/256-1
    H,Gg=np.asarray(h,float).T,np.asarray(g,float).T; T,a,b=np.tanh(J),np.tanh(H),np.tanh(Gg); es=(a+T*b)/(1+T*a*b); et=(b+T*a)/(1+T*a*b)
    x=m-np.concatenate([es,et,et,es])[None]; s,t,A,Bb=x[:,:8],x[:,8:16],x[:,16:24],x[:,24:]
    print("on" if on else "off","mean z-scale bias %.5f"%x.mean(),"| s-b %.4f (se %.4f)"%c(s,Bb),"| t-a %.4f"%c(t,A)[0],"| config1-config2 %.4f (se %.4f)"%c(x[:,:,:N],x[:,:,N:]),"| step r - r+1 %.4f"%c(x[1:],x[:-1])[0],"| pair i - i+1 %.4f"%c(x[:,:,1:N],x[:,:,:N-1])[0],"| s-a same replica (expected>0 when on) %.3f"%c(s,A)[0],flush=True)
    vs=(1-es**2)/256; lam=0. if not on else ((lambda S:(S(2*(Gg+1))-S(2*(Gg-1)))*(S(2*(H+1))-S(2*(H-1))))(lambda v:1/(1+np.exp(-v)))); print("  var measured/exact s %.4f b %.4f"%tuple(float((q**2).mean()/(vs*(1+lam)/(1-lam)).mean()) for q in (s,Bb)))
P=np.asarray(jax.jit(jax.vmap(lambda k:F.free_hub_mean(k,4,3,2,.5,h,g,64,128)))(keys),float); ex=np.asarray(rw.readout(h,g,.5,4),float); y=P-ex
print("free: bias %.5f se %.5f"%(y.mean(),y.std()/np.sqrt(y.size)),"config1-config2 %.4f (se %.4f)"%c(y[:,:N],y[:,N:]),"step %.4f"%c(y[1:],y[:-1])[0])
