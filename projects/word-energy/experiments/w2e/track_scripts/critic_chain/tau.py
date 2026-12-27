"""Hub autocorrelation through the project's own THRML program (rw_fast.build). argv: emb.npy|npz seedindex warm sweeps N"""
import sys; sys.path[:0]=["."]
import chain as C, rw, rw_fast as F, jax, jax.numpy as jnp, numpy as np, time
from thrml import SamplingSchedule
from thrml.block_sampling import sample_with_observation
from thrml.observers import AbstractObserver
import equinox as eqx
a=np.load(sys.argv[1]); a=a["emb"] if sys.argv[1].endswith("z") else a; e=a[int(sys.argv[2])]; warm,sw,N=map(int,sys.argv[3:6]); D=e.shape[-1]; M=D//3; t=time.time()
o=np.load("../sgns_spin_v1/runs/data.npz"); dp=o["dev_pairs"]; r=np.random.default_rng(3); w,x=dp[r.integers(0,len(dp),N)].T.copy(); neg=r.random(N)<5/6; x[neg]=r.choice(1000,neg.sum(),p=o["noise"])
h,g=jnp.asarray(e[0][w]),jnp.asarray(e[1][x]); P=np.asarray(rw.marginals(rw.log_R(h,g,3)+rw.field_f(M,1.),1.))
class Tr(AbstractObserver):
    which:tuple=eqx.field(static=True)
    def init(self): return 0
    def __call__(self,program,free,clamped,carry,it): return carry,[free[i] for i in self.which]
_,E,ww,col,_=rw.graph(3,2,M,1.); f=rw.node_fields(3,2,M,1.,h,g).T; want=set(range(5*D,5*D+M)); key=jax.random.key(11)
prog,blocks=F.build(jax.random.fold_in(key,1),E.tolist(),ww,col.tolist(),f,want,32,"xoshiro"); k=jax.random.split(key,len(blocks)+1); init=[jax.random.bernoulli(k[j],jax.nn.sigmoid(2*f[np.array(b)])) for j,b in enumerate(blocks)]
keep=tuple(j for j,b in enumerate(blocks) if b[0] in want); ob=Tr(keep); out=sample_with_observation(k[-1],prog,SamplingSchedule(warm,sw,1),init,[],0,ob)[1]
y=np.concatenate([np.asarray(v) for v in out],1); ids=np.concatenate([blocks[j] for j in keep]); y=y[:,np.argsort(ids)].astype(np.float32)   # (sweeps, M, N)
def tau(y,p):
    z=(y-p).reshape(len(y),-1); n=len(z); F_=np.fft.rfft(z,2*n,axis=0); ac=np.fft.irfft((abs(F_)**2).sum(1),2*n)[:n]/(n-np.arange(n)); ac/=ac[0]; T=1.
    for l in range(1,n//5):
        if ac[l]<.02: break
        T+=2*ac[l]
    return T,l
print(f"D={D} N={N} sweeps={sw}: tau hub %.0f (cut %d), tau mean-hub %.0f (cut %d), P bias %.4f, sec %.0f"%(*tau(y,P.T),*tau(y.mean(1),P.mean(1)),(y.mean(0)-P.T).mean(),time.time()-t),flush=True)
