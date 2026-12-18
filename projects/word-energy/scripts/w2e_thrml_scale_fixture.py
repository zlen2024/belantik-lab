"""CPU verification of conditional moments and a real batched THRML smoke."""
import sys
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import logsumexp

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from word_energy.w2e import thrml_scale as S
from word_energy.w2e import scale_selector as M
from word_energy.w2e.scale_independent import LAMBDA

jax.config.update("jax_enable_x64",True)
rng=np.random.default_rng(3)
a=rng.normal(0,.4,M.PARAMETERS)
b=rng.normal(0,.4,M.PARAMETERS)
lam=LAMBDA.astype(np.float64)
sg=np.array([[-1,-1],[-1,1],[1,-1],[1,1]])
def frequencies(a,b,lam):
    h,j,aa=M.unpack(a)
    g,k,bb=M.unpack(b)
    x=h[:,None,:]+j[:,None,:]*sg[:,0,None]
    y=g[:,None,:]+k[:,None,:]*sg[:,1,None]
    u=lam[:M.VISIBLE].reshape(M.BLOCKS,1,M.LEAVES)
    terms=np.stack([x+y+u,x-y-u,-x+y-u,-x-y+u],axis=-1)
    logits=logsumexp(terms,axis=-1).sum(axis=-1)+aa[:,None]*sg[:,0]+bb[:,None]*sg[:,1]
    return np.exp(logits-logsumexp(logits,axis=-1,keepdims=True))
pair=S.conditional_moments(a,b,lam,frequencies(a,b,lam))
zero=np.zeros_like(lam)
free=S.conditional_moments(a,b,zero,frequencies(a,b,zero))
ref=np.concatenate(jax.grad(M.score,argnums=(0,1))(a,b,lam))
err=float(np.max(np.abs(pair-free-ref)))
assert err<1e-10,err
print("CONDITIONAL exact gradient error",err,flush=True)
sampler=S.make_sampler(4,32,128)
sampled=np.asarray(sampler(jnp.asarray([a,b]),jnp.asarray([b,a]),jax.random.key(17)))
ref2=np.concatenate(jax.grad(M.score,argnums=(0,1))(b,a,lam))
error=float(np.sqrt(np.mean((sampled-np.stack([ref,ref2]))**2)))
assert np.isfinite(error) and error<.08,error
print("THRML batched smoke RMS",error,flush=True)
