"""Dynamic, FIT-only hard negatives for the frozen Wikilex V1 objective."""
from __future__ import annotations
from collections import defaultdict
import json,time
import numpy as np
from word_energy.w2e import wikilex as W,wikilex_v2 as V,e1_lexical as L,ising_ensemble as E,e1_direct as D

SEEDS=(17,29,43)
ARMS=('hard','random')
REFRESH=(1,3)
REPLACE=8
SHORT=512
MINER_BATCH=64
AUDIT=64

def build_veto(data,rows,cand):
    """Compact FIT coordinates; preserve all original rows and all known positives."""
    allowed=data['fit_allowed'];fids=data['family_ids'];fit_ids=np.flatnonzero(allowed)
    remap=np.full(len(allowed),-1,np.int32);remap[fit_ids]=np.arange(len(fit_ids))
    if not allowed[rows].all() or not allowed[cand].all():raise RuntimeError('Forbidden FIT row')
    family_rows=defaultdict(list)
    for j,f in enumerate(fids[fit_ids]):family_rows[int(f)].append(j)
    weak=defaultdict(set)
    for a,b in data['weak_family']:weak[int(a)].add(int(b));weak[int(b)].add(int(a))
    positives=defaultdict(list)
    for a,b in data['fit_pos']:positives[int(a)].append(int(b))
    bans=[]
    for a,c in zip(rows,cand):
        af=int(fids[a]);blocked=weak[af]|{af}
        ban=set(int(j) for j in remap[c])|set(int(j) for j in remap[positives[int(a)]])
        ban.add(int(remap[a]))
        for family in blocked:ban.update(family_rows[family])
        assert -1 not in ban
        bans.append(np.asarray(sorted(ban),np.int32))
    return fit_ids,remap,bans

def batch_mask(n,bans,indices):
    keep=np.ones((len(indices),n),bool)
    for j,i in enumerate(indices):keep[j,bans[int(i)]]=False
    if np.min(keep.sum(1))<=SHORT:raise RuntimeError('Insufficient eligible mining candidates')
    return keep

def make_miner():
    import jax
    import jax.numpy as jnp
    @jax.jit
    def shortlist(h,norm,query,keep):
        a=h[query];q=(2*(a@h.T)-norm[query,None]-norm[None,:])/8
        vals,ix=jax.lax.top_k(jnp.where(keep,q,-jnp.inf),SHORT+1)
        short=ix[:,:SHORT];s=D.stable(a[:,None,:],h[short])
        vs,order=jax.lax.top_k(s,REPLACE)
        return jnp.take_along_axis(short,order,axis=1),vs,vals[:,-1]
    @jax.jit
    def exhaustive(h,row,keep):
        s=jnp.where(keep,D.stable(h[row],h),-jnp.inf)
        return jax.lax.top_k(s,REPLACE)
    return shortlist,exhaustive

def mine(fields,queries,bans,epoch,seed):
    import jax
    import jax.numpy as jnp
    start=time.monotonic();f=jnp.asarray(fields);norm=(f*f).sum(1)
    radius=float(jnp.max(jnp.abs(f)));coefficient=float(1/np.cosh(radius)**2)
    # Deliberately conservative engineering guard on float32 GEMM Q and exact score.
    q_guard=2e-4*float(jnp.max(norm))+1e-6;s_guard=3e-6
    sh,full=make_miner();n=len(f);result=np.empty((len(queries),REPLACE),np.int32);scores=np.empty_like(result,dtype=np.float32)
    fallback=0
    for lo in range(0,len(queries),MINER_BATCH):
        hi=min(lo+MINER_BATCH,len(queries));rows=np.arange(lo,hi);size=len(rows);pad=np.pad(rows,(0,MINER_BATCH-size),mode='edge')
        keep=batch_mask(n,bans,pad);ix,ss,bound=map(np.asarray,sh(f,norm,jnp.asarray(queries[pad]),jnp.asarray(keep)))
        # S <= coefficient*Q for every eligible omitted candidate; numerical audits below.
        certain=ss[:size,-1]>coefficient*(bound[:size]+q_guard)+s_guard
        result[lo:hi]=ix[:size];scores[lo:hi]=ss[:size]
        for local in np.flatnonzero(~certain):
            v,idx=map(np.asarray,full(f,jnp.asarray(queries[lo+local]),jnp.asarray(keep[local])))
            result[lo+local]=idx;scores[lo+local]=v;fallback+=1
    probes=np.random.default_rng(77121+seed+100*epoch).choice(len(queries),min(AUDIT,len(queries)),replace=False)
    recall=[]
    for i in probes:
        keep=batch_mask(n,bans,[i])[0];v,idx=map(np.asarray,full(f,jnp.asarray(queries[i]),jnp.asarray(keep)))
        recall.append(len(set(idx)&set(result[i]))/REPLACE)
        if set(idx)!=set(result[i]):raise RuntimeError('Shortlist/full exact audit failed')
    # Independent float64 affinity and full ranking on three FIT-only probes.
    host=np.asarray(fields)
    for i in probes[:3]:
        keep=batch_mask(n,bans,[i])[0];q=host[queries[i]];s=np.empty(n,np.float64)
        for lo in range(0,n,4096):
            hi=min(lo+4096,n);s[lo:hi]=E.affinity(q,host[lo:hi])
        s[~keep]=-np.inf;idx=np.lexsort((np.arange(n),-s))[:REPLACE]
        if set(idx)!=set(result[i]):raise RuntimeError('Float64 full ranking audit failed')
    return result,scores,{'fallback_rows':fallback,'certified_rows':len(queries)-fallback,'audited':len(probes),'audit_recall':float(np.mean(recall)),'radius':radius,'coefficient':coefficient,'q_guard':q_guard,'score_guard':s_guard,'seconds':time.monotonic()-start}

def random_match(hard,bans,bins,seed,epoch):
    rng=np.random.default_rng(seed+74083+epoch*1000);pool={b:np.flatnonzero(bins==b) for b in np.unique(bins)}
    out=np.empty_like(hard);overlap=0
    for i,picks in enumerate(hard):
        blocked=set(map(int,bans[i]));chosen=[]
        for pick in picks:
            candidates=pool[bins[pick]]
            # Rejection sampling is uniform conditional on eligibility and no replacement.
            for _ in range(128):
                candidate=int(rng.choice(candidates))
                if candidate not in blocked:break
            else:
                available=[int(x) for x in candidates if int(x) not in blocked]
                if not available:raise RuntimeError('Matched random bin exhausted')
                candidate=int(rng.choice(available))
            chosen.append(candidate);blocked.add(candidate)
        out[i]=chosen;overlap+=len(set(picks)&set(chosen))
    assert np.array_equal(bins[out],bins[hard])
    return out,overlap

def verify_refresh(picks,bans):
    for i,row in enumerate(picks):
        if len(set(row))!=REPLACE or np.intersect1d(row,bans[i]).size:raise RuntimeError('Invalid refreshed negative')

def train(stage,initial,lists,count_file,arm,seed,out,commit=lambda:None):
    import jax
    import jax.numpy as jnp
    jax.config.update('jax_default_matmul_precision','highest')
    start=time.monotonic();ids,fields=L.load_initial(initial);data=W.load_stage(stage);file=lists/'fit_lists.npz'
    if E.sha(file)!=V.LIST_SHA:raise RuntimeError('FIT list hash mismatch')
    cmeta=json.loads((count_file.parent/'counts.json').read_text())
    if E.sha(count_file)!=cmeta['hashes']['counts']:raise RuntimeError('Counts mismatch')
    with np.load(count_file,allow_pickle=False) as f:freq=f['fit']
    with np.load(file,allow_pickle=False) as f:rows,cand,w,mu,basis=[f[k] for k in ('rows','candidates','weights','mu','basis')]
    V.verify_fit(data,rows,cand,w);fit_ids,remap,bans=build_veto(data,rows,cand)
    fit_rows=remap[rows];compact=remap[cand];fixed_cand=cand.copy();bins=np.floor(np.log2(1+freq[fit_ids].astype(float))).astype(np.int32)
    h=jnp.asarray(fields);u=jnp.asarray(basis);x=(h-jnp.asarray(mu))@u;fh=h[fit_ids];fx=x[fit_ids]
    rng=np.random.default_rng(seed);p=(jnp.zeros((W.PC,W.PC),h.dtype),jnp.asarray(rng.normal(0,W.PC**-.5,(W.PC,W.PC)),h.dtype),jnp.zeros((W.PC,W.PC),h.dtype))
    m=jax.tree.map(jnp.zeros_like,p);v=jax.tree.map(jnp.zeros_like,p);_,vg=W.make_loss(D.stable)
    @jax.jit
    def update(p,m,v,g,step):
        norm=jnp.sqrt(sum(jnp.sum(a*a) for a in g));g=jax.tree.map(lambda a:a*jnp.minimum(1.,1./jnp.maximum(norm,1e-20)),g)
        m=jax.tree.map(lambda a,b:.9*a+.1*b,m,g);v=jax.tree.map(lambda a,b:.999*a+.001*b*b,v,g)
        p=jax.tree.map(lambda a,b,c:a*(1-1e-7)-.001*(b/(1-.9**step))/(jnp.sqrt(c/(1-.999**step))+1e-8),p,m,v)
        return p,m,v
    @jax.jit
    def materialize(p,hh,xx):return W.transform(hh,xx,u,p)
    @jax.jit
    def selected_scores(f,q,pick):return D.stable(f[q,None,:],f[pick])
    out.mkdir(parents=True,exist_ok=True);snapshots={0:p};history=[{'epoch':0}];step=0;refresh=[]
    for epoch in range(1,7):
        order=rng.permutation(len(rows));losses=[]
        for lo in range(0,len(rows),W.BATCH):
            ind=order[lo:lo+W.BATCH];active=np.arange(W.BATCH)<len(ind);ind=np.pad(ind,(0,W.BATCH-len(ind)),mode='edge')
            loss,g=vg(p,fh,fx,u,jnp.asarray(fit_rows[ind]),jnp.asarray(compact[ind]),jnp.asarray(w[ind]),jnp.asarray(active))
            step+=1;p,m,v=update(p,m,v,g,jnp.asarray(step,jnp.float32));losses.append(float(loss))
        if not np.isfinite(losses).all():raise RuntimeError('Nonfinite optimization')
        row={'epoch':epoch,'loss':float(np.mean(losses))}
        if epoch in W.EPOCHS:snapshots[epoch]=p
        history.append(row);print('DYN_EPOCH',arm,seed,epoch,row['loss'],flush=True)
        if epoch in REFRESH:
            f=materialize(p,fh,fx)
            if arm=='hard':
                hard,hs,diagnostic=mine(f,fit_rows,bans,epoch,seed)
                chosen,overlap=hard,hard.size
            else:
                source=out.parent/f'hard_{seed}';source_meta=json.loads((source/'done.json').read_text())
                src=source/f'refresh_{epoch}.npz';expected=next(r['sha256'] for r in source_meta['refresh'] if r['epoch']==epoch)
                if E.sha(src)!=expected:raise RuntimeError('Hard frequency replay hash mismatch')
                with np.load(src,allow_pickle=False) as ref:
                    assert np.array_equal(ref['rows'],rows)
                    hard=remap[ref['chosen']];hs=ref['scores']
                    assert (hard>=0).all() and np.array_equal(bins[hard],ref['frequency_bins'])
                chosen,overlap=random_match(hard,bans,bins,seed,epoch)
                diagnostic={'frequency_replay_source_sha256':expected,'matched_bin_fraction':1.0}
            verify_refresh(chosen,bans);compact[:,-REPLACE:]=chosen;cand=fit_ids[compact]
            assert np.array_equal(cand[:,:-REPLACE],fixed_cand[:,:-REPLACE])
            V.verify_fit(data,rows,cand,w)
            actual=[]
            for lo in range(0,len(rows),W.BATCH):
                hi=min(lo+W.BATCH,len(rows));actual.append(np.asarray(selected_scores(f,jnp.asarray(fit_rows[lo:hi]),jnp.asarray(chosen[lo:hi]))))
            actual=np.concatenate(actual)
            path=out/f'refresh_{epoch}.npz';np.savez(path,rows=rows,candidates=cand,chosen=fit_ids[chosen],hard_reference=fit_ids[hard],scores=actual,hard_scores=hs,frequency_bins=bins[chosen])
            diagnostic.update({'epoch':epoch,'count':int(chosen.size),'hard_mean':float(hs.mean()),'chosen_mean':float(actual.mean()),'hard_overlap':overlap,'sha256':E.sha(path)})
            refresh.append(diagnostic);print('DYN_REFRESH',arm,seed,diagnostic,flush=True)
            bans=[np.union1d(b,r).astype(np.int32) for b,r in zip(bans,chosen)]
    # No validation until all updates finish. Only evaluation-eligible rows are compiled here.
    eval_ids=np.flatnonzero(data['eval_allowed']);emap=np.full(len(ids),-1,np.int32);emap[eval_ids]=np.arange(len(eval_ids))
    val=data['val_anchors'];gold=defaultdict(set)
    for a,b in data['val_pos']:gold[int(a)].add(int(b))
    @jax.jit
    def top(f,a):
        s=D.stable(f[a],f).at[a].set(-jnp.inf);return jax.lax.top_k(s,10)[1]
    def evaluate(params):
        f=materialize(params,h[eval_ids],x[eval_ids]);rr=[];ranks=[]
        for a in val:
            order=eval_ids[np.asarray(top(f,emap[a]))];rank=next((j+1 for j,b in enumerate(order) if b in gold[int(a)]),None)
            rr.append(1./rank if rank else 0.);ranks.extend(order.tolist())
        return {'MRR10':float(np.mean(rr)),'hit_count':int(np.count_nonzero(rr)),'rr':rr,'hub_top_count':int(np.unique(ranks,return_counts=True)[1].max())}
    best=None;best_metric=None;best_epoch=None
    for epoch,params in snapshots.items():
        metric=evaluate(params);history[epoch]['validation']=metric
        if best_metric is None or metric['MRR10']>best_metric['MRR10']+1e-12:best,best_metric,best_epoch=params,metric,epoch
        print('DYN_VAL',arm,seed,epoch,metric['MRR10'],flush=True)
    artifacts={}
    for label,params,epoch in [('selected',best,best_epoch),('last',p,6)]:
        new=np.asarray(materialize(params,h,x));drift=np.linalg.norm(new-fields,axis=1)
        if not np.isfinite(new).all() or drift.max()>W.RADIUS+2e-6 or abs(new).max()>.500001:raise RuntimeError('Compiled field bounds')
        path=out/f'{label}.npz';np.savez(path,ids=ids,fields=new)
        mp=out/f'{label}_map.npz';np.savez(mp,mu=mu,basis=basis,b=np.asarray(params[0]),w1=np.asarray(params[1]),w2=np.asarray(params[2]))
        artifacts[label]={'epoch':epoch,'sha256':E.sha(path),'map_sha256':E.sha(mp),'max_drift':float(drift.max()),'mean_drift':float(drift.mean()),'max_field':float(abs(new).max()),'validation':best_metric if label=='selected' else history[-1]['validation']}
    result={'arm':arm,'seed':seed,'history':history,'refresh':refresh,'artifacts':artifacts,'stage_sha256':W.STAGE_SHA,'lists_sha256':V.LIST_SHA,'initial_sha256':L.INIT_SHA,'device':jax.devices()[0].device_kind,'jax':jax.__version__,'seconds':time.monotonic()-start}
    (out/'done.json').write_text(json.dumps(result,indent=2));commit();return result

def fixture():
    import jax.numpy as jnp
    rng=np.random.default_rng(912);a=rng.uniform(-.5,.5,(500,12));b=rng.uniform(-.5,.5,(500,12));q=-((a-b)**2).sum(1)/8;s=E.affinity(a,b)
    assert np.all(s>=q-1e-12) and np.all(s<=q/np.cosh(.5)**2+1e-12)
    h=rng.normal(0,.035,(800,12)).astype(np.float32);queries=np.array([25,36,57,62]);bans=[np.array([i,21,501,652]) for i in queries]
    winners,_,meta=mine(h,queries,bans,1,17);verify_refresh(winners,bans)
    bins=np.arange(len(h))%4;picks,overlap=random_match(winners,bans,bins,17,1);verify_refresh(picks,bans)
    assert np.array_equal(bins[picks],bins[winners])
    return {'curvature_bounds':True,'mine_audit':meta,'random_frequency_matched':True,'random_overlap':overlap, 'gradient_fixture':W.fixture()}

