import sys,os; sys.path[:0]=[os.path.dirname(os.path.abspath(__file__))]
from lib import *
print("train edges",(part==0).sum(),"val",(part==1).sum(),"rep",(part==2).sum(),"perplexity",np.exp(-(lambda p:(p*np.log(p+1e-30)).sum(1))(np.diff(np.concatenate([np.zeros((n,1)),Z["cdf"]],1),axis=1))).mean())
r=np.random.default_rng(0); M=8; e=np.tanh(r.normal(0,1,(M,5))).astype(np.float32); Y=np.array(list(itertools.product((-1.,1.),repeat=M)))
for t in ("chain:0","chain:1.25","ring:1.25","skip:1,.4","ladder:1,1","grid4:.5,.5"):
    if t=="grid4:.5,.5": t="grid4:.5"
    lw=sum(K*Y[:,i]*Y[:,j] for i,j,K in edges(t,M)); w=np.exp(lw)[:,None]*np.prod(1+Y[:,:,None]*e[None],1); m=(w[:,None]*Y[:,:,None]).sum(0)/w.sum(0); print(t,"max err",abs(np.asarray(marg(t)(jnp.asarray(e)))-m).max())
m=np.asarray(marg("chain:1.25")(jnp.asarray(e))); print("ffbs err",abs(np.asarray(ffbs(jax.random.key(1),jnp.asarray(e),float(np.tanh(1.25)),40000))-m).max())
print("teacher",evaluate(X)); 
U,sv,_=np.linalg.svd(X-X.mean(0),full_matrices=False)
for D in (24,48,96,192):
    for a in (1.,.5): r=dict(job=f"pca{a} {D}",**evaluate(unit(U[:,:D]*sv[:D]**a))); print(json.dumps(r),flush=True); open(P+"/res.jsonl","a").write(json.dumps(r)+"\n")
for a in (("w2v","-",48,.2,0,600000),("own","chain:1.25",48,.56,0,600000)): run(*a)
