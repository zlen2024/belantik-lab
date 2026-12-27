# DEV only: J=.25 with offset; and balanced 1:1 negatives (K=1), no offset.
import sys; S=sys.argv[1]; sys.path.insert(0,S)
import numpy as np, jax.numpy as jnp, diagnose as d
np.seterr(all='ignore'); N=600_000; L5=-float(np.log(5))
def go(tag,**k):
    r=[d.fit(seed=s,positives=N,**k) for s in (0,1,2)]; g=[x['gain'] for x in r]
    print(tag,k,'G',None if None in g else round(float(np.mean(g)),4),[x and round(x,4) for x in g],'sat',round(r[0]['saturated'],3),flush=True)
if sys.argv[2]=='a':
    for lr in (.8,1.6): go('J.25 off',arm='exact',J=.25,lr=lr,off=L5)
    go('J.25 no off',arm='exact',J=.25,lr=.8)
    go('J1 no off',arm='exact',J=1.,lr=.8)
else:
    d.K=1; d.LAB=jnp.tile(jnp.arange(2)==0,d.B)
    for lr in (.2,.4,.8): go('K1 w2v',arm='w2v',J=.5,lr=lr)
    for lr in (.8,1.6,3.2): go('K1 ising',arm='exact',J=.5,lr=lr)
