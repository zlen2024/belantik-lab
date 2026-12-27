"""Track B sampler, THRML only. Same target distribution per pair as rw.sampled_grad, fewer spin updates.
on  : hub known (+1). Same 5 sites of the switch gadget; two replicas of (s,t): s-a carries J with fields (h,g), t-b carries J with fields (g,h). c, s-b, t-a off.
off : hub -1 means no coupling, so E_off[s] depends on the word only: one uncoupled chain per WORD of the batch, shared by its pairs.
free: unchanged (full switch graph), hub counts only."""
import jax, jax.numpy as jnp, numpy as np
from functools import lru_cache
from thrml import Block, SamplingSchedule, SpinNode, sample_states
from thrml.models import IsingEBM, IsingSamplingProgram
import rw
@lru_cache(None)
def nodes(n): x,y=[SpinNode() for _ in range(n)],[SpinNode() for _ in range(n)]; return x,y,list(zip(x,y))
def on_moments(key,h,g,warm,S,J=None):
    """(N,D) fields -> (N,2D) estimates of E[s],E[t] with hub=+1; 2 replicas, opposite update order."""
    N,D=h.shape; n=2*N*D; x,y,e=nodes(n); J=rw.J if J is None else J
    fx=jnp.concatenate([h.ravel(),g.ravel()]); fy=jnp.concatenate([g.ravel(),h.ravel()]); k=jax.random.split(key,3)
    m=IsingEBM(x+y,e,jnp.concatenate([fx,fy]),jnp.full(n,J,h.dtype),jnp.array(1.,h.dtype)); pr=IsingSamplingProgram(m,[Block(x),Block(y)],[])
    init=[jax.random.bernoulli(k[i],jax.nn.sigmoid(2*f)) for i,f in enumerate((fx,fy))]
    q=sample_states(k[2],pr,SamplingSchedule(warm,S,1),init,[],[Block(x+y)])[0].mean(0,dtype=h.dtype)*2-1
    q=q.reshape(2,2,N,D); return jnp.concatenate([(q[0,0]+q[1,1])/2,(q[0,1]+q[1,0])/2],1)
def off_moments(key,f,S):
    """Uncoupled spins with fields f (any shape, even size); THRML needs an edge list, so the two halves are joined with weight 0."""
    n=f.size//2; x,y,e=nodes(n); v=f.ravel(); k=jax.random.split(key,3)
    m=IsingEBM(x+y,e,v,jnp.zeros(n,f.dtype),jnp.array(1.,f.dtype)); pr=IsingSamplingProgram(m,[Block(x),Block(y)],[])
    init=[jax.random.bernoulli(k[i],.5,(n,)) for i in (0,1)]
    return (sample_states(k[2],pr,SamplingSchedule(1,S,1),init,[],[Block(x+y)])[0].mean(0,dtype=f.dtype)*2-1).reshape(f.shape)
def grad(K,c,L,on=(256,64),S_off=256,S_free=128,warm_on=8,warm_free=64,KN=5):
    """f(key, emb(2,V,D), w, x, label) -> dh, dg. Pairs come in groups of 1+KN, the positive first.
    (All V words are sampled in the off phase: fixed shapes for jit; only the ~810 used per batch are needed.)"""
    def f(key,emb,w,x,label):
        h,g=emb[0][w],emb[1][x]; N,D=h.shape; M=D//c; k=jax.random.split(key,4); ip=np.arange(0,N,KN+1); im=np.setdiff1d(np.arange(N),ip)
        m=jnp.zeros((N,2*D),h.dtype).at[ip].set(on_moments(k[0],h[ip],g[ip],warm_on,on[0])).at[im].set(on_moments(k[1],h[im],g[im],warm_on,on[1]))
        off=off_moments(k[2],emb,S_off); d=m-jnp.concatenate([off[0][w],off[1][x]],1)
        P=rw.draw(k[3],c,L,M,K,h,g,None,warm_free,S_free)[:,:,5*D:5*D+M].mean((0,2),dtype=h.dtype); d=(P-label)[:,None]*d
        return d[:,:D],d[:,D:]
    return f
