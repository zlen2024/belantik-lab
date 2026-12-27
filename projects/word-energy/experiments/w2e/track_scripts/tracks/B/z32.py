"""rms z of the on-phase THRML estimate at D=32 using the EXACT variance (sample variance of 8 repeats is 0 for nearly frozen spins); also warm-up 8 bias."""
import sys,numpy as np,jax,jax.numpy as jnp
sys.path.insert(0,sys.argv[1]); import fast
p=jnp.asarray(np.load("runs/arch_wheel_c4_K0.5_D32_lr0.4.npy"),jnp.float32); r=np.random.default_rng(3); w,x=r.integers(0,1000,(2,192)); h,g=p[0][w],p[1][x]
f=jax.jit(lambda k:fast.on_moments(k,h,g,8,64)); R=64; m=np.mean([np.asarray(f(jax.random.key(i)),dtype=float) for i in range(R)],0)
h,g=np.asarray(h,float),np.asarray(g,float); T=np.tanh(1.); a,b=np.tanh(h),np.tanh(g); ex=np.concatenate([(a+T*b)/(1+T*a*b),(b+T*a)/(1+T*a*b)],1); sg=lambda x:1/(1+np.exp(-2*x))
l=(sg(g+1)-sg(g-1))*(sg(h+1)-sg(h-1)); v=np.tile((1+l)/(1-l),(1,2))*(1-ex**2)/(128*R); q=(m-ex)/np.sqrt(v); print("rms z",(q**2).mean()**.5,"mean z",q.mean(),"max |bias|",abs(m-ex).max(),"rms bias",((m-ex)**2).mean()**.5)
