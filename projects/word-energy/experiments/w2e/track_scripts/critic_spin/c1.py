# DEV only. Imports existing diagnose.fit unchanged.
import sys, json
S=sys.argv[1]; sys.path.insert(0,S)
import numpy as np, diagnose as d
np.seterr(all='ignore'); N=600_000
L5=-float(np.log(5))
def go(tag,**k):
    r=[d.fit(seed=s,**k) for s in (0,1,2)]; g=[x['gain'] for x in r]
    print(tag,k,'G',None if None in g else round(float(np.mean(g)),4),[x and round(x,4) for x in g],'sat',round(r[0]['saturated'],3),'rms',round(r[0]['h_rms'],2),flush=True)
for lr in (.2,.25,.3): go('w2v',arm='w2v',J=.5,lr=lr,positives=N)
for lr in (.4,.8,1.6,3.2): go('ising',arm='exact',J=.5,lr=lr,positives=N)
for lr in (.2,.3): go('w2v off',arm='w2v',J=.5,lr=lr,positives=N,off=L5)
for lr in (.8,1.6): go('ising off',arm='exact',J=.5,lr=lr,positives=N,off=L5)
for lr in (.8,): go('ising wrong-sign off',arm='exact',J=.5,lr=lr,positives=N,off=-L5)
