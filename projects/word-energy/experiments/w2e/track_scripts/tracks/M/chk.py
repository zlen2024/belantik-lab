import sys; sys.path.insert(0,"../../../.tmp/tracks/M")
import jax,jax.numpy as jnp,numpy as np,rw,rw_fast as F
D=8;N=1536;R=12;r=np.random.default_rng(0);h,g=(jnp.asarray(r.normal(0,.6,(N,D)),jnp.float32) for _ in range(2));T=np.tanh(1.);th,tg=(np.tanh(np.asarray(x,float)) for x in (h,g));q=1+T*th*tg
_,E,w,col,_=rw.graph(4,3,2,.5); S={tuple(sorted(e)) for e in E.tolist()}; names=rw.graph(4,3,2,.5)[0]; ix={n:i for i,n in enumerate(names)}
print("edge s-a, t-b wujud:",all(tuple(sorted((ix[f"{u}{d}"],ix[f"{v}{d}"]))) in S and col[ix[f"{u}{d}"]]!=col[ix[f"{v}{d}"]] for d in range(D) for u,v in (("s","a"),("t","b"))))
for on,ref,Sm in ((True,np.c_[(th+T*tg)/q,(tg+T*th)/q],256),(False,np.c_[th,tg],128)):
    f=jax.jit(lambda k:F.clamped_moments(k,h,g,on,16 if on else 0,Sm)); m=np.stack([np.asarray(f(jax.random.key(i)),float) for i in range(R)]);e=m-ref
    print("on" if on else "off","slope",round((m.mean(0)*ref).sum()/(ref**2).sum(),4),"var x sweep / bebas",round((e**2).mean()/(1-ref**2).mean()*Sm,3),"bias",round(e.mean(),5),flush=True)
lab=jnp.tile(jnp.arange(6)==0,256).astype(jnp.float32);e=np.asarray(jnp.concatenate(rw.pooled_grad(.5,4)(None,h,g,lab),1));f=jax.jit(F.sampled_grad(.5,4,3,512,256,128,16,64));x=np.stack([np.asarray(jnp.concatenate(f(jax.random.key(i),h,g,lab),1)) for i in range(6)])
print("grad slope",round(float((x*e).sum((1,2)).mean()/(e*e).sum()),4),"noise/signal",round(float(((x-e)**2).mean()**.5/(e**2).mean()**.5),3))
