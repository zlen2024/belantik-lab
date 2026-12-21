"""Run matched Wikilex V2 GPU ablations. Historical rank jobs follow frozen validation selection."""
import hashlib,json,sys
from pathlib import Path
import modal
ROOT=Path(__file__).resolve().parents[1];LOCAL=ROOT/'experiments/w2e/wikilex_v2';BASE=Path('/results/wikilex_v2')
INIT=Path('/results/e1_rank_v1/exact/selected.npz');LISTS=Path('/results/wikilex_v1/inputs')
OLD=Path('/results/e1_direct_v1/inputs');DIVERSE=Path('/results/e1_scale_v1/inputs')
image=(modal.Image.from_id('im-XBsJotZ03hrX4GP5jLMTWO').env({'OPENBLAS_NUM_THREADS':'4','OMP_NUM_THREADS':'4','MKL_NUM_THREADS':'4'})
       .add_local_file(ROOT/'word_energy/__init__.py','/root/word_energy/__init__.py')
       .add_local_dir(ROOT/'word_energy/w2e','/root/word_energy/w2e',ignore=['**/__pycache__/**']))
label_image=image.add_local_file(ROOT/'experiments/w2e/wikilex_v1/wikilex_pairs.npz','/input/wikilex_pairs.npz')
volume=modal.Volume.from_name('word2energy-wt103-scale');app=modal.App('word2energy-wikilex-v2')
@app.function(image=label_image,gpu='L4',cpu=4,memory=8192,timeout=1800,retries=0,volumes={'/results':volume})
def train(config,arm,seed):
    from word_energy.w2e import wikilex_v2 as V
    volume.reload();return V.train(Path('/input/wikilex_pairs.npz'),INIT,LISTS,config,arm,seed,BASE/f'{config}_{arm}_{seed}',volume.commit)
@app.function(image=image,gpu='L4',cpu=4,memory=8192,timeout=900,retries=0,volumes={'/results':volume})
def rank(config,arm,seed,anchors):
    import numpy as np
    import jax
    import jax.numpy as jnp
    from word_energy.w2e import e1_direct as D,e1_lexical as L,e1_scale as S,ising_ensemble as E
    volume.reload();ids,_=L.load_initial(INIT);old,*_=S.load_inputs(OLD)
    file=DIVERSE/'diverse.npz'
    if E.sha(file)!=json.loads((DIVERSE/'diverse.json').read_text())['sha256']:raise RuntimeError('Candidate mismatch')
    with np.load(file,allow_pickle=False) as f:q,c=f['queries'],f['candidates']
    find={int(w):i for i,w in enumerate(ids)};lookup={int(w):i for i,w in enumerate(q)}
    folder=BASE/f'{config}_{arm}_{seed}';meta=json.loads((folder/'done.json').read_text())['selected'];path=folder/'selected.npz'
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
    result={'config':config,'arm':arm,'seed':seed,'epoch':meta['epoch'],'checkpoint_sha256':meta['sha256'],'anchors':anchors,'full':full,'fixed':fixed}
    (BASE/f'{config}_{arm}_{seed}_rankings.json').write_text(json.dumps(result));volume.commit();return result
@app.local_entrypoint()
def main(rank_only:bool=False):
    LOCAL.mkdir(parents=True,exist_ok=True);sys.path.insert(0,str(ROOT));from word_energy.w2e import wikilex_v2 as V
    if not rank_only:
        jobs={k:train.spawn(*k) for k in V.JOBS};print('TRAIN_CALLS',{str(k):j.object_id for k,j in jobs.items()},flush=True)
        for (c,a,s),j in jobs.items():
            r=j.get();(LOCAL/f'{c}_{a}_{s}_done.json').write_text(json.dumps(r,indent=2));print('DONE',c,a,s,r['selected']['epoch'],r['selected']['validation']['MRR10'],flush=True)
    done={k:json.loads((LOCAL/f'{k[0]}_{k[1]}_{k[2]}_done.json').read_text()) for k in V.JOBS}
    import numpy as np
    means={c:float(np.mean([done[c,'exact',s]['selected']['validation']['MRR10'] for s in V.SEEDS])) for c in V.CONFIGS}
    chosen=max(V.CONFIGS,key=lambda c:(means[c],-list(V.CONFIGS).index(c)))
    primary_seed=max(V.SEEDS,key=lambda s:(done[chosen,'exact',s]['selected']['validation']['MRR10'],-s))
    keys=[(c,'exact',max(V.SEEDS,key=lambda s:(done[c,'exact',s]['selected']['validation']['MRR10'],-s))) for c in V.CONFIGS]
    keys+= [(chosen,'exact',s) for s in V.SEEDS]+[(chosen,'shuffled',max(V.SEEDS,key=lambda s:(done[chosen,'shuffled',s]['selected']['validation']['MRR10'],-s))),('full','quad',max(V.SEEDS,key=lambda s:(done['full','quad',s]['selected']['validation']['MRR10'],-s)))]
    keys=list(dict.fromkeys(keys))
    selection={'config':chosen,'seed':primary_seed,'validation_means':means,'rank_jobs':[list(k) for k in keys],'checkpoints':{'_'.join(map(str,k)):done[k]['selected']['sha256'] for k in V.JOBS}}
    p=LOCAL/'selection.json';p.write_text(json.dumps(selection,indent=2));print('SELECTION',hashlib.sha256(p.read_bytes()).hexdigest(),chosen,primary_seed,means,flush=True)
    from word_energy.w2e import big
    _,idx,panel=big.load_panel();anchors=[idx[r['anchor']] for r in panel]
    jobs={k:rank.spawn(*k,anchors) for k in keys};print('RANK_CALLS',{str(k):j.object_id for k,j in jobs.items()},flush=True)
    for (c,a,s),j in jobs.items():
        r=j.get();(LOCAL/f'{c}_{a}_{s}_rankings.json').write_text(json.dumps(r,indent=2))
    print('RANKINGS_READY',flush=True)
