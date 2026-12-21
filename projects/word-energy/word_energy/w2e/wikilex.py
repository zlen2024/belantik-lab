"""Family-disjoint Wiktionary supervision, compiled into unary Ising fields."""
from __future__ import annotations
from collections import defaultdict
import json,time
import numpy as np
from word_energy.w2e import e1_direct as D,e1_scale as S,ising_ensemble as E,e1_lexical as L

STAGE_SHA='6ebce65f7e6fcb1913caf9501b7f364f418b8e0796729131102ed180bb1ccc4c'
PC=192
P=8
N=32
BATCH=256
RADIUS=.28
TAU=.005
MARGIN=.005
EPOCHS=(0,1,3,6)
SEEDS=(17,29,43)
ARMS=('exact','quad','shuffled')

def load_stage(path):
    if E.sha(path)!=STAGE_SHA:raise RuntimeError('Wrong lexical labels')
    with np.load(path,allow_pickle=False) as f:return {k:f[k] for k in f.files}

def prepare(stage,initial,root,diverse,out,commit=lambda:None):
    start=time.monotonic();ids,h=L.load_initial(initial);data=load_stage(stage)
    allowed=data['fit_allowed'];fid=data['family_ids'];fit=data['fit_pos']
    old,*_=S.load_inputs(root)
    path=diverse/'diverse.npz'
    if E.sha(path)!=json.loads((diverse/'diverse.json').read_text())['sha256']:raise RuntimeError('Diverse list mismatch')
    with np.load(path,allow_pickle=False) as f:dq,dc=f['queries'],f['candidates']
    lookup={int(a):i for i,a in enumerate(dq)}
    if E.sha(root/'counts.npz')!=json.loads((root/'counts.json').read_text())['hashes']['counts']:raise RuntimeError('Counts mismatch')
    with np.load(root/'counts.npz',allow_pickle=False) as f:freq=f['fit']
    buckets=np.floor(np.log2(freq.astype(float)+1)).astype(int);pool=np.flatnonzero(allowed)
    bp={k:pool[buckets[pool]==k] for k in np.unique(buckets[pool])}
    weak=defaultdict(set);ant=defaultdict(set);other=defaultdict(set);pos=defaultdict(list)
    for a,b in data['weak_family']:weak[int(a)].add(int(b));weak[int(b)].add(int(a))
    for edges,adj in ((data['fit_ant'],ant),(data['fit_other'],other)):
        for a,b in edges:adj[int(a)].add(int(b));adj[int(b)].add(int(a))
    for (a,b),w in zip(fit,data['fit_weight']):pos[int(a)].append((int(b),float(w)))
    rng=np.random.default_rng(48310);rows=[];candidates=[];weights=[];sources=np.zeros(5,int)
    for a,positives in sorted(pos.items()):
        # Prefer reciprocal synonyms; stable random ordering of ties.
        ordered=sorted(positives,key=lambda t:(-t[1],(t[0]*2654435761+a*2246822519)%2**32))
        selected=ordered[:P];pids=[b for b,_ in selected];w=[w for _,w in selected]
        banned=weak[int(fid[a])]|{int(fid[a])};seen={a,*[b for b,_ in positives]};chosen=[]
        def add(items,count,source):
            n=0
            for b in items:
                if n>=count:break
                b=int(b)
                if allowed[b] and b not in seen and int(fid[b]) not in banned:
                    chosen.append(b);seen.add(b);n+=1;sources[source]+=1
        def ranked(items):
            arr=np.asarray(list(items),np.int32)
            return arr[np.lexsort((arr,-E.affinity(h[a],h[arr])))] if len(arr) else arr
        add(ranked(sorted(ant[a])),4,0);add(ranked(sorted(other[a])),4,1)
        add(ranked(old[a]),12,2)
        add(dc[lookup[a],64:] if a in lookup else [],8,3)
        matched=bp.get(buckets[a],pool)
        attempts=0
        while len(chosen)<N:
            add(rng.choice(matched if attempts<8 else pool,128,replace=True),N-len(chosen),4)
            attempts+=1
            if attempts>100:raise RuntimeError('Cannot fill negatives')
        k=len(pids);rows.append(a);candidates.append(pids+[pids[0]]*(P-k)+chosen);weights.append(w+[0.]*(P-k))
    rows=np.asarray(rows,np.int32);cand=np.asarray(candidates,np.int32);weight=np.asarray(weights,np.float32)
    if not allowed[rows].all() or not allowed[cand].all():raise RuntimeError('Forbidden FIT endpoint')
    for a,c,w in zip(rows,cand,weight):
        negatives=c[P:]
        if len(set(negatives))!=N or any(int(fid[b]) in weak[int(fid[a])]|{int(fid[a])} for b in negatives):
            raise RuntimeError('False-negative family')
        if set(c[:P][w>0])&set(negatives):raise RuntimeError('Positive in negatives')
    endpoints=np.unique(fit.ravel());x=h[endpoints].astype(np.float64);mu=x.mean(0);x-=mu
    eigen,u=np.linalg.eigh(x.T@x/len(x));basis=u[:,-PC:].astype(np.float32)
    piv=np.argmax(abs(basis),axis=0);basis*=np.where(basis[piv,np.arange(PC)]<0,-1.,1.)
    out.mkdir(parents=True,exist_ok=True);file=out/'fit_lists.npz'
    np.savez(file,rows=rows,candidates=cand,weights=weight,mu=mu.astype(np.float32),basis=basis)
    meta={'sha256':E.sha(file),'stage_sha256':STAGE_SHA,'anchors':len(rows),'active_positives':int((weight>0).sum()),'negative_counts':list(map(int,sources)),'pca_endpoints':len(endpoints),'pca_variance':float(eigen[-PC:].sum()/eigen.sum()),'excluded_fit_endpoints':0,'seconds':time.monotonic()-start}
    (out/'fit_lists.json').write_text(json.dumps(meta,indent=2));commit();return meta

def shuffle_labels(cand,weight,seed):
    rng=np.random.default_rng(seed);result=cand.copy()
    for i,(c,w) in enumerate(zip(cand,weight)):
        k=int((w>0).sum());p=rng.permutation(np.r_[c[:k],c[P:]])
        result[i]=np.r_[p[:k],np.repeat(p[0],P-k),p[k:]]
    return result

def transform(h,x,u,params):
    import jax
    import jax.numpy as jnp
    b,w1,w2=params
    rms=jnp.sqrt(jnp.mean(x*x,axis=-1,keepdims=True)+1e-12)
    delta=(x@b+rms*(jax.nn.gelu((x/rms)@w1)@w2))@u.T
    scale=RADIUS/jnp.sqrt(jnp.maximum(jnp.sum(delta*delta,axis=-1,keepdims=True),RADIUS**2))
    return jnp.clip(h+delta*scale,-.5,.5)

def make_loss(score):
    import jax
    import jax.numpy as jnp
    from jax.scipy.special import logsumexp
    def loss(params,h,x,u,rows,cand,w,active):
        a=transform(h[rows],x[rows],u,params)
        c=transform(h[cand],x[cand],u,params)
        s=score(a[:,None,:],c)
        zp=s[:,:P]/TAU;ln=logsumexp((s[:,P:]+MARGIN)/TAU,axis=1)
        lp=logsumexp(jnp.where(w>0,zp,-jnp.inf),axis=1)
        any_hit=jnp.logaddexp(lp,ln)-lp
        per_pos=(w*jax.nn.softplus(ln[:,None]-zp)).sum(1)/w.sum(1)
        return ((any_hit+per_pos)*.5*active).sum()/active.sum()
    return jax.jit(loss),jax.jit(jax.value_and_grad(loss))

def train(stage,initial,lists,arm,seed,out,commit=lambda:None):
    import jax
    import jax.numpy as jnp
    jax.config.update('jax_default_matmul_precision','highest')
    start=time.monotonic();ids,fields=L.load_initial(initial);data=load_stage(stage)
    meta=json.loads((lists/'fit_lists.json').read_text());file=lists/'fit_lists.npz'
    if E.sha(file)!=meta['sha256']:raise RuntimeError('Training list mismatch')
    with np.load(file,allow_pickle=False) as f:rows,cand,w,mu,basis=[f[k] for k in ('rows','candidates','weights','mu','basis')]
    if not data['fit_allowed'][rows].all() or not data['fit_allowed'][cand].all():raise RuntimeError('Excluded identity')
    if arm=='shuffled':cand=shuffle_labels(cand,w,seed+9173)
    rng=np.random.default_rng(seed);h=jnp.asarray(fields);u=jnp.asarray(basis);x=(h-jnp.asarray(mu))@u
    p=(jnp.zeros((PC,PC),h.dtype),jnp.asarray(rng.normal(0,PC**-.5,(PC,PC)),h.dtype),jnp.zeros((PC,PC),h.dtype))
    m=jax.tree.map(jnp.zeros_like,p);v=jax.tree.map(jnp.zeros_like,p);_,vg=make_loss(D.quadratic if arm=='quad' else D.stable)
    @jax.jit
    def update(p,m,v,g,step):
        norm=jnp.sqrt(sum(jnp.sum(a*a) for a in g));g=jax.tree.map(lambda a:a*jnp.minimum(1.,1./jnp.maximum(norm,1e-20)),g)
        m=jax.tree.map(lambda a,b:.9*a+.1*b,m,g);v=jax.tree.map(lambda a,b:.999*a+.001*b*b,v,g)
        p=jax.tree.map(lambda a,b,c:a*(1-1e-7)-.001*(b/(1-.9**step))/(jnp.sqrt(c/(1-.999**step))+1e-8),p,m,v)
        return p,m,v
    @jax.jit
    def materialize(p):return transform(h,x,u,p)
    @jax.jit
    def top(f,a,mask):
        s=jnp.where(mask,D.stable(f[a],f),-jnp.inf).at[a].set(-jnp.inf)
        return jax.lax.top_k(s,10)[1]
    val=data['val_anchors'];gold=defaultdict(set)
    for a,b in data['val_pos']:gold[int(a)].add(int(b))
    mask=jnp.asarray(data['eval_allowed'])
    def evaluate(params):
        f=materialize(params);rr=[]
        for a in val:
            order=np.asarray(top(f,a,mask));rank=next((j+1 for j,b in enumerate(order) if b in gold[int(a)]),None)
            rr.append(1./rank if rank else 0.)
        return {'MRR10':float(np.mean(rr)),'hit_count':int(np.count_nonzero(rr)),'anchors':len(rr),'rr':rr}
    base=evaluate(p);best=p;best_metric=base;best_epoch=0;history=[{'epoch':0,'validation':base}];step=0
    print('WIKILEX_BASE',arm,seed,base['MRR10'],flush=True)
    for epoch in range(1,max(EPOCHS)+1):
        order=rng.permutation(len(rows));losses=[]
        for lo in range(0,len(rows),BATCH):
            ind=order[lo:lo+BATCH];active=np.arange(BATCH)<len(ind);ind=np.pad(ind,(0,BATCH-len(ind)),mode='edge')
            loss,g=vg(p,h,x,u,jnp.asarray(rows[ind]),jnp.asarray(cand[ind]),jnp.asarray(w[ind]),jnp.asarray(active))
            step+=1;p,m,v=update(p,m,v,g,jnp.asarray(step,jnp.float32));losses.append(float(loss))
        if not np.isfinite(losses).all():raise RuntimeError('Nonfinite optimization')
        row={'epoch':epoch,'loss':float(np.mean(losses))}
        if epoch in EPOCHS:
            metric=evaluate(p);row['validation']=metric
            if metric['MRR10']>best_metric['MRR10']+1e-12:best,best_metric,best_epoch=p,metric,epoch
            print('WIKILEX_EPOCH',arm,seed,epoch,row['loss'],metric['MRR10'],flush=True)
        history.append(row)
    out.mkdir(parents=True,exist_ok=True);fields_new=np.asarray(materialize(best));drift=np.linalg.norm(fields_new-fields,axis=1)
    if not np.isfinite(fields_new).all() or drift.max()>RADIUS+1e-6 or abs(fields_new).max()>.500001:raise RuntimeError('Compiled field bounds')
    dest=out/'selected.npz';np.savez(dest,ids=ids,fields=fields_new)
    map_path=out/'selected_map.npz';np.savez(map_path,mu=mu,basis=basis,b=np.asarray(best[0]),w1=np.asarray(best[1]),w2=np.asarray(best[2]))
    result={'arm':arm,'seed':seed,'history':history,'selected':{'epoch':best_epoch,'validation':best_metric,'sha256':E.sha(dest),'map_sha256':E.sha(map_path),'max_drift':float(drift.max()),'mean_drift':float(drift.mean()),'max_field':float(abs(fields_new).max())},'stage_sha256':STAGE_SHA,'lists_sha256':meta['sha256'],'initial_sha256':L.INIT_SHA,'device':jax.devices()[0].device_kind,'jax':jax.__version__,'seconds':time.monotonic()-start}
    (out/'done.json').write_text(json.dumps(result,indent=2));commit();return result

def fixture():
    import jax
    import jax.numpy as jnp
    jax.config.update('jax_enable_x64',True)
    rng=np.random.default_rng(742);h=jnp.asarray(rng.normal(0,.04,(48,12)));u=jnp.asarray(np.linalg.qr(rng.normal(size=(12,5)))[0]);x=h@u
    p=(jnp.zeros((5,5)),jnp.asarray(rng.normal(0,.4,(5,5))),jnp.zeros((5,5)))
    np.testing.assert_array_equal(transform(h,x,u,p),h)
    c=np.array([[1,2]+[1]*6+list(range(3,35)),[2]*8+list(range(3,35))]);w=np.array([[1,.5]+[0]*6,[1]+[0]*7])
    args=(h,x,u,jnp.array([0,1]),jnp.asarray(c),jnp.asarray(w),jnp.array([True,False]))
    direction=tuple(jnp.asarray(rng.normal(size=(5,5))) for _ in range(3))
    errors={}
    for name,score in [('exact',D.stable),('quad',D.quadratic)]:
        loss,vg=make_loss(score);value,g=vg(p,*args)
        assert np.isfinite(value) and all(np.isfinite(a).all() for a in g)
        eps=1e-6;fd=(loss(jax.tree.map(lambda a,b:a+eps*b,p,direction),*args)-loss(jax.tree.map(lambda a,b:a-eps*b,p,direction),*args))/(2*eps)
        analytic=sum(jnp.sum(a*b) for a,b in zip(g,direction));np.testing.assert_allclose(fd,analytic,atol=1e-7)
        errors[name]=float(abs(fd-analytic))
    assert np.all(shuffle_labels(c,w,17)[:,P:]!=0)
    return errors
