# Split estimator at TRAINED embeddings (step1 exact seed 0), FIT pairs only; with and without offset field.
import sys; S=sys.argv[1]; sys.path.insert(0,S)
import numpy as np, jax, jax.numpy as jnp, spin_sgns as M
from data import OUT, V
z=np.load(OUT); r=np.random.default_rng(5); B=1536; e=np.load(S+'/runs/step1.npz')['exact'][0]
p=z['fit_pairs'][r.integers(0,len(z['fit_pairs']),B//6)]; neg=r.choice(V,(B//6,5),p=z['noise'])
w=np.repeat(p[:,0],6); c=np.concatenate([p[:,1:],neg],1).ravel(); l=jnp.asarray(np.arange(B)%6==0)
h,g=jnp.asarray(e[0][w]),jnp.asarray(e[1][c]); G=M.PairGraph(8,.5); b0=M.bias_y
for off in (0.,-float(np.log(5))):
    M.bias_y=lambda D,J,off=off:b0(D,J)+off/2
    f0=lambda h,g:jax.nn.softplus(-jnp.where(l,1.,-1.)*(M.score(h,g,.5)+off)).sum()
    ex=np.concatenate(jax.grad(f0,(0,1))(h,g),1)
    f=jax.jit(M.sampled_pair_grad(G,16,32,16,32,'split')); n=16; q=np.stack([np.concatenate(f(jax.random.key(i),h,g,l),1) for i in range(n)])
    m=q.mean(0); s=q.std(0,ddof=1)/n**.5; dots=(q*ex).sum((1,2))/(ex**2).sum()
    print('off',round(off,2),'slope',dots.mean(),'+-',dots.std(ddof=1)/n**.5,'noise',((q-ex)**2).mean()**.5,'exact',(ex**2).mean()**.5,'bias_rms',max(0,((m-ex)**2).mean()-(s**2).mean())**.5,flush=True)
