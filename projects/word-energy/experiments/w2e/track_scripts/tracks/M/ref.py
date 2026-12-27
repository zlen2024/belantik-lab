"""python ref.py ARM D lr,lr seeds  -> exact / Word2Vec references, scored on the OLD v1 DEV; appended to ref.jsonl"""
import sys,json; arm,D,lrs,seeds=sys.argv[1],int(sys.argv[2]),sys.argv[3],sys.argv[4]; sys.argv=['x']; sys.path.insert(0,'.')
import numpy as np,jax.numpy as jnp,train as T
from eval_old import gain,d,n
def w2v(e):
    s=(e[0][d[:,0]]*e[1][d[:,1]]).sum(1); return float(np.mean([((s>t)+.5*(s==t)).mean() for t in ((e[0][d[:,0]]*e[1][n[:,k]]).sum(1) for k in range(n.shape[1]))]))-.5
for lr in map(float,lrs.split(',')):
    for s in map(int,seeds.split(',')):
        e=T.train(arm,D,lr,s)[0]; r=dict(arm=arm,D=D,lr=lr,seed=s,gain=round(w2v(e) if arm=='w2v' else gain(jnp.asarray(e)),5)); print(r,flush=True)
        open('../../../.tmp/tracks/M/ref.jsonl','a').write(json.dumps(r)+'\n')
