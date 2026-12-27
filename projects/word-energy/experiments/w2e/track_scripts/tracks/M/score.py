"""python score.py modal_out/x.npz  -> OLD v1 DEV gain of every config, ratio to references at the same seed (ref.jsonl)"""
import sys,json; p=sys.argv[1]; sys.argv=['x']; sys.path.insert(0,'.')
import numpy as np,jax.numpy as jnp
from eval_old import gain
R=[json.loads(l) for l in open('../../../.tmp/tracks/M/ref.jsonl')]; e=np.load(p)['emb']; I=json.load(open(p[:-3]+'json')); D=I['D']
# one lr per arm, chosen by mean over seeds (not per seed)
def best(arm):
    L={r['lr'] for r in R if r['arm']==arm and r['D']==D}; m={l:{r['seed']:r['gain'] for r in R if (r['arm'],r['D'],r['lr'])==(arm,D,l)} for l in L}
    l=max(m,key=lambda k:np.mean(list(m[k].values()))); return l,m[l]
G={}
for (s,l),x in zip(I['configs'],e): G.setdefault(l,{})[s]=gain(jnp.asarray(x))
(le,ex),(lw,wv)=best('wheel'),best('w2v'); print('D',D,'exact lr',le,ex,'| w2v lr',lw,wv,'| cost USD',I.get('usd_full_run_estimate'),I['device'])
for l,g in G.items():
    print('lr',l,{s:round(v,4) for s,v in g.items()},'/exact',{s:round(v/ex[s],3) for s,v in g.items() if s in ex},'mean %.3f'%(np.mean([g[s] for s in g])/np.mean([ex[s] for s in g])),'/w2v mean %.3f'%(np.mean([g[s] for s in g])/np.mean([wv[s] for s in g])))
