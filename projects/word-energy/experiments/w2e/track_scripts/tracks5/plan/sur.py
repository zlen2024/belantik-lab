"""surrogate of the pooled integer rule: r = sum over hubs of (reads - target); lsb is 2^-13/M so the step matches the own rule."""
import big, jax, jax.numpy as jnp, numpy as np; from big import rw, c; import runpy, sys
def surr(key, h, g, label, K, S):
    k = jax.random.split(key, 3); D = h.shape[1]; M = D//c; P = rw.marginals(rw.log_R(h,g,c)+rw.field_f(M,K),K)
    # independent hub draws would understate the noise of the mean, so the hubs of one read share one uniform with prob .5 (chain correlation, rough)
    u = jax.random.uniform(k[0], (8,)+P.shape); v = jax.random.uniform(jax.random.fold_in(k[0],1), (8,P.shape[0],1)); m = jax.random.bernoulli(jax.random.fold_in(k[0],2), .5 if K else 0., (8,P.shape[0],1))
    bit = (jnp.where(m, v, u) < P).sum(0).astype(jnp.float32); a,b,t = jnp.tanh(h),jnp.tanh(g),np.tanh(rw.J); z = 1+t*a*b
    on = jnp.concatenate([(a+t*b)/z,(b+t*a)/z],1); off = jnp.concatenate([a,b],1); n = (on-off)*S + jnp.sqrt((big.TAU_ON*(1-on**2)+1-off**2)*S/2)*jax.random.normal(k[1],on.shape)
    r = (bit-8*label[:,None]).sum(1,keepdims=True); return -jnp.round(r*jnp.round(n)).astype(jnp.int32), bit
