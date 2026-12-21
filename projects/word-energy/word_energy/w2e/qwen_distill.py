"""Distill FIT-only lexical-substitution rankings into bounded unary Ising fields."""
from __future__ import annotations
import json,time
from collections import defaultdict
from pathlib import Path
import numpy as np
from word_energy.w2e import lexsub_teacher as T, ising_ensemble as E, e1_direct as D, wikilex as W

SEED=17
EPOCHS=(0,1,3,6,12)
BATCH=128
POS=10
HARD=32
RANDOM=16
TAU=.005
RANK=128

def lists(record,data):
    allowed=data['fit_allowed'];family=data['family_ids'];pool=np.flatnonzero(allowed)
    q=np.sort(np.random.default_rng(48311).choice(np.unique(data['fit_pos'][:,0]),4096,replace=False))
    if record['scope']!='fit' or record['queries']!=q.tolist() or record['revision']!=T.REVISION or record['vector_sha256']!=T.VECTOR_SHA or record['neighbor_sha256']!=T.NEIGHBOR_SHA:raise ValueError('Teacher identity mismatch')
    positives=defaultdict(set)
    for a,b in data['fit_pos']:positives[int(a)].add(int(b))
    weak=defaultdict(set)
    for a,b in data['weak_family']:weak[int(a)].add(int(b));weak[int(b)].add(int(a))
    rng=np.random.default_rng(SEED);rows=[]
    for a,p,b in zip(q,record['ranks']['rrf'],record['baseline']):
        p=list(map(int,p));b=list(map(int,b))
        if len(set(p))!=POS or a in p or not allowed[p].all() or not allowed[b].all():raise ValueError('Invalid teacher ranking')
        denied={int(a),*p,*positives[int(a)]};bad=weak[int(family[a])]|{int(family[a])}
        neg=[]
        for v in b:
            if v not in denied and int(family[v]) not in bad:neg.append(v);denied.add(v)
            if len(neg)==HARD:break
        while len(neg)<HARD+RANDOM:
            v=int(rng.choice(pool))
            if v not in denied and int(family[v]) not in bad:neg.append(v);denied.add(v)
        rows.append(p+neg)
    cand=np.asarray(rows,np.int32)
    assert allowed[q].all() and allowed[cand].all() and not np.intersect1d(q,data['val_anchors']).size
    return q,cand

def transform(x,params):
    import jax.numpy as jnp
    a,b=params
    z=x+(x@a)@b
    z=z/jnp.maximum(jnp.linalg.norm(z,axis=-1,keepdims=True),1e-12)
    return .5*z

def make_loss():
    import jax
    import jax.numpy as jnp
    def loss(params,x,q,c,active):
        f=transform(x[q],params);g=transform(x[c],params)
        scores=D.stable(f[:,None,:],g)/TAU
        weights=jnp.reciprocal(jnp.log2(jnp.arange(POS,dtype=scores.dtype)+2));weights/=weights.sum()
        ce=-(jax.nn.log_softmax(scores,axis=-1)[:,:POS]*weights).sum(axis=-1)
        return (ce*active).sum()/active.sum()
    return jax.jit(jax.value_and_grad(loss))

def train(stage,vector,record_path,out,commit=lambda:None):
    import jax
    import jax.numpy as jnp
    from jax import lax
    start=time.monotonic();jax.config.update('jax_default_matmul_precision','highest')
    data=W.load_stage(stage);record=json.loads(record_path.read_text());q,c=lists(record,data)
    if E.sha(vector)!=T.VECTOR_SHA:raise ValueError('Wrong static vectors')
    with np.load(vector,allow_pickle=False) as f:ids=f['ids'];x=E.normalize(f['vectors'])
    if x.shape!=(149459,768):raise ValueError('Wrong vector shape')
    x=jnp.asarray(x);rng=np.random.default_rng(SEED)
    p=(jnp.asarray(rng.normal(0,768**-.5,(768,RANK)),dtype=x.dtype),jnp.zeros((RANK,768),x.dtype))
    m=jax.tree.map(jnp.zeros_like,p);v=jax.tree.map(jnp.zeros_like,p);vg=make_loss()
    @jax.jit
    def update(p,m,v,g,step):
        norm=jnp.sqrt(sum(jnp.sum(a*a) for a in g));g=jax.tree.map(lambda a:a*jnp.minimum(1.,1./jnp.maximum(norm,1e-20)),g)
        m=jax.tree.map(lambda a,b:.9*a+.1*b,m,g);v=jax.tree.map(lambda a,b:.999*a+.001*b*b,v,g)
        p=jax.tree.map(lambda a,b,c:a-.001*(b/(1-.9**step))/(jnp.sqrt(c/(1-.999**step))+1e-8),p,m,v)
        return p,m,v
    @jax.jit
    def fields(p):return transform(x,p)
    @jax.jit
    def top(f,a,mask):
        scores=jnp.where(mask,D.stable(f[a],f),-jnp.inf).at[a].set(-jnp.inf)
        return lax.top_k(scores,10)[1]
    val=data['val_anchors'];gold=defaultdict(set)
    for a,b in data['val_pos']:gold[int(a)].add(int(b))
    mask=jnp.asarray(data['eval_allowed'])
    def evaluate(p):
        f=fields(p);rr=[]
        for a in val:
            order=np.asarray(top(f,a,mask));hit=next((j+1 for j,b in enumerate(order) if b in gold[int(a)]),None);rr.append(1/hit if hit else 0.)
        return {'MRR10':float(np.mean(rr)),'hits':int(np.count_nonzero(rr)),'rr':rr}
    out.mkdir(parents=True,exist_ok=True)
    def save(name,p):
        f=np.asarray(fields(p));f=np.pad(f,((0,0),(0,900-f.shape[1])))
        if not np.isfinite(f).all() or np.max(abs(f))>.500001:raise ValueError('Invalid fields')
        path=out/f'{name}.npz';np.savez(path,ids=ids,fields=f);return E.sha(path)
    base=evaluate(p);base_sha=save('static',p);best=p;best_val=base;best_epoch=0;hist=[{'epoch':0,'validation':base}];step=0
    print('DISTILL_BASE',base['MRR10'],flush=True)
    for epoch in range(1,max(EPOCHS)+1):
        losses=[]
        for batch in np.array_split(rng.permutation(len(q)),len(q)//BATCH):
            loss,g=vg(p,x,jnp.asarray(q[batch]),jnp.asarray(c[batch]),jnp.ones(len(batch),bool));step+=1;p,m,v=update(p,m,v,g,jnp.asarray(step,jnp.float32));losses.append(float(loss))
        if not np.isfinite(losses).all():raise ValueError('Nonfinite loss')
        row={'epoch':epoch,'loss':float(np.mean(losses))}
        if epoch in EPOCHS:
            result=evaluate(p);row['validation']=result
            if result['MRR10']>best_val['MRR10']+1e-12:best,best_val,best_epoch=p,result,epoch
            print('DISTILL_EPOCH',epoch,row['loss'],result['MRR10'],flush=True)
        hist.append(row)
    selected_sha=save('selected',best);final_sha=save('trained_final',p)
    report={'seed':SEED,'fit_teacher_sha':E.sha(record_path),'stage_sha':W.STAGE_SHA,'vector_sha':T.VECTOR_SHA,'history':hist,'static_sha':base_sha,'selected_sha':selected_sha,'final_sha':final_sha,'selected_epoch':best_epoch,'selected_validation':best_val,'fit_anchors':len(q),'candidates':c.shape[1],'device':jax.devices()[0].device_kind,'jax':jax.__version__,'seconds':time.monotonic()-start}
    (out/'done.json').write_text(json.dumps(report,indent=2));commit();return report

def fixture():
    import jax
    import jax.numpy as jnp
    jax.config.update('jax_enable_x64',True)
    rng=np.random.default_rng(17);x=jnp.asarray(E.normalize(rng.normal(size=(80,12))),dtype=jnp.float64)
    p=(jnp.asarray(rng.normal(size=(12,4))*.1),jnp.asarray(rng.normal(size=(4,12))*.1));q=jnp.array([0,1]);c=jnp.asarray(np.stack([np.arange(2,60),np.arange(3,61)]));act=jnp.array([True,True]);vg=make_loss()
    value,g=vg(p,x,q,c,act);direction=tuple(jnp.asarray(rng.normal(size=a.shape)) for a in p);eps=1e-6
    plus=vg(jax.tree.map(lambda a,b:a+eps*b,p,direction),x,q,c,act)[0];minus=vg(jax.tree.map(lambda a,b:a-eps*b,p,direction),x,q,c,act)[0]
    error=abs(float((plus-minus)/(2*eps)-sum(jnp.sum(a*b) for a,b in zip(g,direction))))
    assert error<1e-7 and abs(np.linalg.norm(np.asarray(transform(x,p)),axis=1)-.5).max()<1e-12
    return {'gradient_error':error,'fixture':E.fixture()['enumeration_max_abs']}
