"""Modal context bag preparation, matched training, and gated historical evaluation."""
import hashlib,json,sys
from pathlib import Path
import modal
ROOT=Path(__file__).resolve().parents[1];LOCAL=ROOT/'experiments/w2e/wikilex_context_v1';BASE=Path('/results/wikilex_context_v1')
PREV=ROOT/'experiments/w2e/wikilex_v1';INIT=Path('/results/e1_rank_v1/exact/selected.npz');LISTS=Path('/results/wikilex_v1/inputs')
OLD=Path('/results/e1_direct_v1/inputs');DIVERSE=Path('/results/e1_scale_v1/inputs')
CORPUS=ROOT/'experiments/w2e/ising_ensemble_v1/train.txt.gz';VOCAB=ROOT/'experiments/w2e/corpus103/vocab150k.json'
image=(modal.Image.from_id('im-XBsJotZ03hrX4GP5jLMTWO').env({'OPENBLAS_NUM_THREADS':'4','OMP_NUM_THREADS':'4','MKL_NUM_THREADS':'4'})
       .add_local_file(ROOT/'word_energy/__init__.py','/root/word_energy/__init__.py')
       .add_local_dir(ROOT/'word_energy/w2e','/root/word_energy/w2e',ignore=['**/__pycache__/**']))
label_image=image.add_local_file(PREV/'wikilex_pairs.npz','/input/wikilex_pairs.npz')
prep_image=label_image.add_local_file(CORPUS,'/input/train.txt.gz').add_local_file(VOCAB,'/input/vocab.json')
volume=modal.Volume.from_name('word2energy-wt103-scale');app=modal.App('word2energy-wikilex-context')
@app.function(image=prep_image,cpu=8,memory=32768,timeout=1800,retries=0,volumes={'/results':volume})
def prepare():
    from word_energy.w2e import wikilex_context as C
    volume.reload();return C.prepare(Path('/input/train.txt.gz'),json.loads(Path('/input/vocab.json').read_text()),Path('/input/wikilex_pairs.npz'),INIT,LISTS,OLD/'counts.npz',BASE/'inputs',volume.commit)
@app.function(image=label_image,gpu='L4',cpu=4,memory=16384,timeout=1800,retries=0,volumes={'/results':volume})
def train(arm,seed):
    from word_energy.w2e import wikilex_context as C
    volume.reload();return C.train(Path('/input/wikilex_pairs.npz'),INIT,LISTS,BASE/'inputs',arm,seed,BASE/f'{arm}_{seed}',volume.commit)
@app.function(image=image,gpu='L4',cpu=4,memory=8192,timeout=900,retries=0,volumes={'/results':volume})
def rank(arm,seed,anchors):
    import numpy as np
    import jax
    import jax.numpy as jnp
    from word_energy.w2e import e1_direct as D,e1_lexical as L,e1_scale as S,ising_ensemble as E
    volume.reload();ids,_=L.load_initial(INIT);old,*_=S.load_inputs(OLD)
    file=DIVERSE/'diverse.npz'
    if E.sha(file)!=json.loads((DIVERSE/'diverse.json').read_text())['sha256']:raise RuntimeError('Candidate mismatch')
    with np.load(file,allow_pickle=False) as f:q,c=f['queries'],f['candidates']
    find={int(w):i for i,w in enumerate(ids)};lookup={int(w):i for i,w in enumerate(q)}
    folder=BASE/f'{arm}_{seed}';meta=json.loads((folder/'done.json').read_text())['artifacts']['selected'];path=folder/'selected.npz'
    if E.sha(path)!=meta['sha256']:raise RuntimeError('Wrong checkpoint')
    with np.load(path,allow_pickle=False) as f:fields=f['fields'];assert np.array_equal(ids,f['ids'])
    h=jnp.asarray(fields)
    @jax.jit
    def score(i):return D.stable(h[i],h)
    for probe in np.random.default_rng(4833).choice(len(ids),3,replace=False):
        s=np.asarray(score(probe)).copy();s[probe]=-np.inf
        if not np.array_equal(np.lexsort((ids,-s))[:10],E.rank_fields(fields,int(probe))):raise RuntimeError('GPU CPU parity failure')
    full=[];fixed=[]
    for a in anchors:
        if a not in find:full.append([]);fixed.append([]);continue
        i=find[a];s=np.asarray(score(i)).copy();s[i]=-np.inf
        full.append(ids[np.lexsort((ids,-s))[:10]].tolist())
        pool=c[lookup[i]] if i in lookup else old[i]
        fixed.append(ids[pool[np.lexsort((ids[pool],-s[pool]))[:10]]].tolist())
    result={'arm':arm,'seed':seed,'epoch':meta['epoch'],'checkpoint_sha256':meta['sha256'],'anchors':anchors,'full':full,'fixed':fixed}
    (BASE/f'{arm}_{seed}_rankings.json').write_text(json.dumps(result));volume.commit();return result

@app.local_entrypoint()
def main(resume:bool=False,rank_only:bool=False):
    LOCAL.mkdir(parents=True,exist_ok=True);sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
    import numpy as np
    from word_energy.w2e import wikilex_context as C,wikilex as W
    from w2e_eval_wikilex_v2 import family_clusters
    from w2e_eval_plan_a import ci
    if not rank_only:
        if not resume:
            job=prepare.spawn();print('PREP_CALL',job.object_id,flush=True);result=job.get();(LOCAL/'manifest.json').write_text(json.dumps(result,indent=2));print('PREP_DONE',result,flush=True)
        elif not (LOCAL/'manifest.json').exists():raise RuntimeError('Missing completed prep')
        jobs={(a,s):train.spawn(a,s) for a in C.ARMS for s in C.SEEDS};print('TRAIN_CALLS',{str(k):j.object_id for k,j in jobs.items()},flush=True)
        for (a,s),j in jobs.items():
            r=j.get();(LOCAL/f'{a}_{s}_done.json').write_text(json.dumps(r,indent=2));print('DONE',a,s,r['artifacts']['selected']['epoch'],r['artifacts']['selected']['validation']['MRR10'],flush=True)
    done={(a,s):json.loads((LOCAL/f'{a}_{s}_done.json').read_text()) for a in C.ARMS for s in C.SEEDS}
    data=W.load_stage(PREV/'wikilex_pairs.npz');clusters=family_clusters(data)
    v1=np.mean([json.loads((PREV/f'exact_{s}_done.json').read_text())['history'][-1]['validation']['rr'] for s in C.SEEDS],axis=0)
    means={a:np.mean([done[a,s]['history'][-1]['validation']['rr'] for s in C.SEEDS],axis=0) for a in C.ARMS}
    comparisons={'context_vs_v1':ci(means['context']-v1,clusters),'context_vs_shuffle':ci(means['context']-means['shuffled_context'],clusters)}
    passed=all(c['L95']>0 for c in comparisons.values())
    seeds={a:max(C.SEEDS,key=lambda s:(done[a,s]['artifacts']['selected']['validation']['MRR10'],-s)) for a in C.ARMS}
    selection={'passed':passed,'comparisons':comparisons,'fixed_epoch6_means':{'v1':float(v1.mean()),**{a:float(v.mean()) for a,v in means.items()}},
        'seeds':seeds,'checkpoints':{f'{a}_{s}':done[a,s]['artifacts']['selected']['sha256'] for a,s in done}}
    p=LOCAL/'selection.json';p.write_text(json.dumps(selection,indent=2));print('GATE',hashlib.sha256(p.read_bytes()).hexdigest(),selection,flush=True)
    if not passed:
        print('GATE_FAILED: no historical ranking',flush=True);return
    from word_energy.w2e import big
    _,idx,panel=big.load_panel();anchors=[idx[r['anchor']] for r in panel]
    keys=[('context',s) for s in C.SEEDS]+[('shuffled_context',seeds['shuffled_context'])]
    jobs={k:rank.spawn(*k,anchors) for k in keys};print('RANK_CALLS',{str(k):j.object_id for k,j in jobs.items()},flush=True)
    for (a,s),j in jobs.items():
        r=j.get();(LOCAL/f'{a}_{s}_rankings.json').write_text(json.dumps(r,indent=2))
    print('RANKINGS_READY',flush=True)
