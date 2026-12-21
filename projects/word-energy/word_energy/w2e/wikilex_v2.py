"""Wikilex V2: retrieval loss, radius and shared-map capacity ablations."""
from __future__ import annotations
from collections import defaultdict
import json
import time
import numpy as np
from word_energy.w2e import wikilex as W,e1_direct as D,e1_lexical as L,ising_ensemble as E

CONFIGS={'rank':(.28,192,'rank'), 'wide':(.55,192,'original'), 'full':(.55,900,'original')}
SEEDS=(17,29,43)
LIST_SHA='e28a0498753ec4bcdb3db7ae4064f4f6b1a64d9d5f43aa57676c023d8fc4f602'
JOBS=tuple((c,a,s) for c in CONFIGS for a in ('exact','shuffled') for s in SEEDS)+tuple(('full','quad',s) for s in SEEDS)

def transform(h,x,basis,params,radius,full):
    import jax
    import jax.numpy as jnp
    b,w1,w2=params
    rms=jnp.sqrt(jnp.mean(x*x,axis=-1,keepdims=True)+1e-12)
    delta=x@b+rms*(jax.nn.gelu((x/rms)@w1)@w2)
    if not full:delta=delta@basis.T
    scale=radius/jnp.sqrt(jnp.maximum(jnp.sum(delta*delta,axis=-1,keepdims=True),radius**2))
    return jnp.clip(h+delta*scale,-.5,.5)

def loss_scores(s,w,objective):
    import jax
    import jax.numpy as jnp
    from jax.scipy.special import logsumexp
    zp=s[:,:W.P]/W.TAU;zn=(s[:,W.P:]+W.MARGIN)/W.TAU
    if objective=='rank':
        pos=jnp.max(jnp.where(w>0,zp,-jnp.inf),axis=1)
        logits=zn-pos[:,None]
        soft_rank=1+jax.nn.sigmoid(logits).sum(1)
        return .5*(1-1/soft_rank)+.5*jax.nn.softplus(logsumexp(logits,axis=1))
    lp=logsumexp(jnp.where(w>0,zp,-jnp.inf),axis=1);ln=logsumexp(zn,axis=1)
    return .5*(jnp.logaddexp(lp,ln)-lp+(w*jax.nn.softplus(ln[:,None]-zp)).sum(1)/w.sum(1))

def make_loss(scorer,radius,full,objective):
    import jax
    def loss(p,h,x,u,rows,cand,w,active):
        a=transform(h[rows],x[rows],u,p,radius,full);c=transform(h[cand],x[cand],u,p,radius,full)
        return (loss_scores(scorer(a[:,None,:],c),w,objective)*active).sum()/active.sum()
    return jax.jit(loss),jax.jit(jax.value_and_grad(loss))

def verify_fit(data,rows,cand,w):
    allowed=data['fit_allowed'];families=data['family_ids'];weak=set(map(tuple,data['weak_family']))
    fit=set(map(tuple,data['fit_pos']))
    assert allowed[rows].all() and allowed[cand].all()
    for a,c,weight in zip(rows,cand,w):
        assert len(set(c[W.P:]))==W.N
        assert all((int(a),int(b)) in fit for b in c[:W.P][weight>0])
        for b in c[W.P:]:
            fa,fb=int(families[a]),int(families[b]);assert fa!=fb and (min(fa,fb),max(fa,fb)) not in weak
    assert set(families[np.unique(np.r_[rows,cand.ravel()])]).isdisjoint(families[np.unique(data['val_pos'])])

def train(stage,initial,lists,config,arm,seed,out,commit=lambda:None):
    import jax
    import jax.numpy as jnp
    jax.config.update('jax_default_matmul_precision','highest')
    start=time.monotonic();radius,dim,objective=CONFIGS[config];full=dim==900
    ids,fields=L.load_initial(initial);data=W.load_stage(stage);file=lists/'fit_lists.npz'
    if E.sha(file)!=LIST_SHA:raise RuntimeError('Training list hash mismatch')
    with np.load(file,allow_pickle=False) as f:rows,cand,w,mu,basis=[f[k] for k in ('rows','candidates','weights','mu','basis')]
    verify_fit(data,rows,cand,w)
    if arm=='shuffled':cand=W.shuffle_labels(cand,w,seed+9173)
    rng=np.random.default_rng(seed);h=jnp.asarray(fields);u=jnp.asarray(basis)
    x=h-jnp.asarray(mu)
    if not full:x=x@u
    width=384 if full else dim
    p=(jnp.zeros((dim,dim),h.dtype),jnp.asarray(rng.normal(0,dim**-.5,(dim,width)),h.dtype),jnp.zeros((width,dim),h.dtype))
    m=jax.tree.map(jnp.zeros_like,p);v=jax.tree.map(jnp.zeros_like,p)
    _,vg=make_loss(D.quadratic if arm=='quad' else D.stable,radius,full,objective)
    @jax.jit
    def update(p,m,v,g,step):
        norm=jnp.sqrt(sum(jnp.sum(a*a) for a in g));g=jax.tree.map(lambda a:a*jnp.minimum(1.,1./jnp.maximum(norm,1e-20)),g)
        m=jax.tree.map(lambda a,b:.9*a+.1*b,m,g);v=jax.tree.map(lambda a,b:.999*a+.001*b*b,v,g)
        p=jax.tree.map(lambda a,b,c:a*(1-1e-7)-.001*(b/(1-.9**step))/(jnp.sqrt(c/(1-.999**step))+1e-8),p,m,v)
        return p,m,v
    @jax.jit
    def materialize(p):return transform(h,x,u,p,radius,full)
    @jax.jit
    def top(f,a,mask):
        s=jnp.where(mask,D.stable(f[a],f),-jnp.inf).at[a].set(-jnp.inf)
        return jax.lax.top_k(s,10)[1]
    val=data['val_anchors'];gold=defaultdict(set)
    for a,b in data['val_pos']:gold[int(a)].add(int(b))
    mask=jnp.asarray(data['eval_allowed'])
    def evaluate(params):
        f=materialize(params);rr=[];all_ranks=[]
        for a in val:
            order=np.asarray(top(f,a,mask));rank=next((j+1 for j,b in enumerate(order) if b in gold[int(a)]),None)
            rr.append(1./rank if rank else 0.);all_ranks.extend(order.tolist())
        return {'MRR10':float(np.mean(rr)),'hit_count':int(np.count_nonzero(rr)),'rr':rr,
                'unique_retrieved':len(set(all_ranks)),'hub_top_count':int(np.unique(all_ranks,return_counts=True)[1].max())}
    base=evaluate(p);best=p;best_metric=base;best_epoch=0;history=[{'epoch':0,'validation':base}];step=0
    print('V2_BASE',config,arm,seed,base['MRR10'],flush=True)
    for epoch in range(1,7):
        order=rng.permutation(len(rows));losses=[]
        for lo in range(0,len(rows),W.BATCH):
            ind=order[lo:lo+W.BATCH];active=np.arange(W.BATCH)<len(ind);ind=np.pad(ind,(0,W.BATCH-len(ind)),mode='edge')
            l,g=vg(p,h,x,u,jnp.asarray(rows[ind]),jnp.asarray(cand[ind]),jnp.asarray(w[ind]),jnp.asarray(active))
            step+=1;p,m,v=update(p,m,v,g,jnp.asarray(step,jnp.float32));losses.append(float(l))
        if not np.isfinite(losses).all():raise RuntimeError('Nonfinite training')
        row={'epoch':epoch,'loss':float(np.mean(losses))}
        if epoch in W.EPOCHS:
            metric=evaluate(p);row['validation']=metric
            if metric['MRR10']>best_metric['MRR10']+1e-12:best,best_metric,best_epoch=p,metric,epoch
            print('V2_EPOCH',config,arm,seed,epoch,row['loss'],metric['MRR10'],flush=True)
        history.append(row)
    out.mkdir(parents=True,exist_ok=True)
    artifacts={}
    for label,params,epoch in [('selected',best,best_epoch),('last',p,6)]:
        new=np.asarray(materialize(params));drift=np.linalg.norm(new-fields,axis=1)
        if not np.isfinite(new).all() or drift.max()>radius+2e-6 or abs(new).max()>.500001:raise RuntimeError('Compiled field bounds')
        path=out/f'{label}.npz'
        # Keep compiled weights for selected checkpoint; last parameters suffice to reconstruct.
        if label=='selected':np.savez(path,ids=ids,fields=new)
        param_path=out/f'{label}_map.npz';np.savez(param_path,mu=mu,basis=basis,b=np.asarray(params[0]),w1=np.asarray(params[1]),w2=np.asarray(params[2]))
        norm=np.linalg.norm(new,axis=1);artifacts[label]={'epoch':epoch,'map_sha256':E.sha(param_path),'max_drift':float(drift.max()),'mean_drift':float(drift.mean()),'cap_fraction':float(np.mean(drift>=.999*radius)),'max_field':float(abs(new).max()),'mean_norm':float(norm.mean()),'min_norm':float(norm.min()),'validation':best_metric if label=='selected' else history[-1]['validation']}
        if label=='selected':artifacts[label]['sha256']=E.sha(path)
    result={'config':config,'arm':arm,'seed':seed,'radius':radius,'dim':dim,'objective':objective,'history':history,'selected':artifacts['selected'],'last':artifacts['last'],'stage_sha256':W.STAGE_SHA,'lists_sha256':LIST_SHA,'initial_sha256':L.INIT_SHA,'device':jax.devices()[0].device_kind,'jax':jax.__version__,'seconds':time.monotonic()-start}
    (out/'done.json').write_text(json.dumps(result,indent=2));commit();return result

def fixture():
    import jax
    import jax.numpy as jnp
    jax.config.update('jax_enable_x64',True)
    rng=np.random.default_rng(344);h=jnp.asarray(rng.normal(0,.04,(48,12)));u=jnp.asarray(np.linalg.qr(rng.normal(size=(12,5)))[0]);errors={}
    c=np.array([[1,2]+[1]*6+list(range(3,35)),[2]*8+list(range(3,35))]);w=np.array([[1,.5]+[0]*6,[1]+[0]*7])
    # Distinct active scores and masked padding.
    for obj,full,radius in [('rank',False,.28),('original',False,.55),('original',True,.55)]:
        x=h if full else h@u;dim=x.shape[1];p=(jnp.zeros((dim,dim)),jnp.asarray(rng.normal(0,.4,(dim,7))),jnp.zeros((7,dim)))
        np.testing.assert_array_equal(transform(h,x,u,p,radius,full),h)
        args=(h,x,u,jnp.array([0,1]),jnp.asarray(c),jnp.asarray(w),jnp.array([True,False]))
        direction=tuple(jnp.asarray(rng.normal(size=a.shape)) for a in p)
        f,g=make_loss(D.stable,radius,full,obj);v,grad=g(p,*args)
        eps=1e-6;fd=(f(jax.tree.map(lambda a,b:a+eps*b,p,direction),*args)-f(jax.tree.map(lambda a,b:a-eps*b,p,direction),*args))/(2*eps)
        analytic=sum(jnp.sum(a*b) for a,b in zip(grad,direction))
        np.testing.assert_allclose(fd,analytic,atol=1e-7);errors[f'{obj}_{full}']=float(abs(fd-analytic))
        q=jax.tree.map(lambda a,b:a+10*b,p,direction);assert np.max(np.linalg.norm(np.asarray(transform(h,x,u,q,radius,full)-h),axis=1))<=radius+1e-9
    return errors
