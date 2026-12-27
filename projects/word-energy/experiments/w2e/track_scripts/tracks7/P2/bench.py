import numpy as np, time, jax, jax.numpy as jnp
a=np.random.rand(512,1536).astype('f'); b=np.random.rand(1536,8960).astype('f')
for n in range(3):
    t=time.time(); a@b; d=time.time()-t; print('np F-ish', 2*512*1536*8960/d/1e9)
bT=b.T.copy()
for n in range(3):
    t=time.time(); a@bT.T; d=time.time()-t; print('np .T', 2*512*1536*8960/d/1e9)
A,Bj=jnp.array(a),jnp.array(b); f=jax.jit(lambda x,y:x@y); f(A,Bj).block_until_ready()
for n in range(3):
    t=time.time(); f(A,Bj).block_until_ready(); d=time.time()-t; print('jax', 2*512*1536*8960/d/1e9)
