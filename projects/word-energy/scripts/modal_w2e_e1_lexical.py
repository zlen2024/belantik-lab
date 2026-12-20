"""Run source/lexeme-disjoint lexical supervision using a shared field map on Modal."""
import hashlib,json,sys
from pathlib import Path
import modal
ROOT=Path(__file__).resolve().parents[1];LOCAL=ROOT/'experiments/w2e/lexical_v1';BASE=Path('/results/e1_lexical_v1')
INIT=Path('/results/e1_rank_v1/exact/selected.npz');OLD=Path('/results/e1_direct_v1/inputs');DIVERSE=Path('/results/e1_scale_v1/inputs')
image=(modal.Image.from_id('im-XBsJotZ03hrX4GP5jLMTWO')
       .env({'OPENBLAS_NUM_THREADS':'4','OMP_NUM_THREADS':'4','MKL_NUM_THREADS':'4'})
       .add_local_file(ROOT/'word_energy/__init__.py','/root/word_energy/__init__.py')
       .add_local_dir(ROOT/'word_energy/w2e','/root/word_energy/w2e',ignore=['**/__pycache__/**']))
label_image=(image.add_local_file(LOCAL/'lexical_pairs.npz','/input/lexical_pairs.npz')
             .add_local_file(LOCAL/'attribution.txt','/input/attribution.txt'))
volume=modal.Volume.from_name('word2energy-wt103-scale');app=modal.App('word2energy-e1-lexical')

@app.function(image=label_image,cpu=8,memory=8192,timeout=900,retries=0,volumes={'/results':volume})
def prepare():
    from word_energy.w2e import e1_lexical as L
    volume.reload();return L.prepare(Path('/input/lexical_pairs.npz'),INIT,OLD,DIVERSE,BASE/'inputs',volume.commit)

@app.function(image=label_image,gpu='L4',cpu=4,memory=8192,timeout=1200,retries=0,volumes={'/results':volume})
def train(arm):
    from word_energy.w2e import e1_lexical as L
    volume.reload();return L.train(Path('/input/lexical_pairs.npz'),INIT,BASE/'inputs',arm,BASE/arm,volume.commit)

@app.function(image=image,gpu='L4',cpu=4,memory=8192,timeout=900,retries=0,volumes={'/results':volume})
def rank(arm,anchors):
    import numpy as np
    import jax
    import jax.numpy as jnp
    from word_energy.w2e import e1_direct as D,e1_lexical as L,e1_scale as S,ising_ensemble as E
    volume.reload();ids,_=L.load_initial(INIT);old,_,_,_,_,_=S.load_inputs(OLD)
    dmeta=json.loads((DIVERSE/'diverse.json').read_text());file=DIVERSE/'diverse.npz'
    if E.sha(file)!=dmeta['sha256']:raise RuntimeError('Candidate mismatch')
    with np.load(file,allow_pickle=False) as f:q,c=f['queries'],f['candidates']
    find={int(w):i for i,w in enumerate(ids)};lookup={int(w):i for i,w in enumerate(q)}
    if arm=='baseline':meta={'selected':{'step':0,'sha256':L.INIT_SHA}};paths={'selected':INIT}
    else:
        done=json.loads((BASE/arm/'done.json').read_text());meta=done['artifacts'];paths={k:BASE/arm/f'{k}.npz' for k in ('selected','last') if k=='selected' or arm=='exact'}
    @jax.jit
    def score(h,i):return D.stable(h[i],h)
    results={};prev=None
    for label,path in paths.items():
        m=meta[label]
        if E.sha(path)!=m['sha256']:raise RuntimeError('Checkpoint identity mismatch')
        if prev is not None and prev['step']==m['step']:
            results[label]={**prev,'checkpoint_sha256':m['sha256']};continue
        with np.load(path,allow_pickle=False) as f:fields=f['fields'];assert np.array_equal(ids,f['ids'])
        h=jnp.asarray(fields)
        for probe in np.random.default_rng(4833).choice(len(ids),3,replace=False):
            s=np.asarray(score(h,probe)).copy();s[probe]=-np.inf
            if not np.array_equal(np.lexsort((ids,-s))[:10],E.rank_fields(fields,int(probe))):raise RuntimeError('GPU CPU parity failure')
        full=[];fixed=[]
        for a in anchors:
            if a not in find:full.append([]);fixed.append([]);continue
            i=find[a];s=np.asarray(score(h,i)).copy();s[i]=-np.inf
            full.append(ids[np.lexsort((ids,-s))[:10]].tolist());pool=c[lookup[i]] if i in lookup else old[i]
            fixed.append(ids[pool[np.lexsort((ids[pool],-s[pool]))[:10]]].tolist())
        prev={'step':m['step'],'checkpoint_sha256':m['sha256'],'full':full,'fixed':fixed};results[label]=prev
    data={'arm':arm,'anchors':anchors,'results':results};(BASE/f'{arm}_rankings.json').write_text(json.dumps(data));volume.commit();return data

@app.local_entrypoint()
def main(resume:bool=False):
    LOCAL.mkdir(parents=True,exist_ok=True)
    if not resume:
        prep=prepare.spawn();print('PREP_CALL',prep.object_id,flush=True);result=prep.get();(LOCAL/'fit_lists.json').write_text(json.dumps(result,indent=2));print('PREP_DONE',result,flush=True)
    else:
        if not (LOCAL/'fit_lists.json').exists():raise RuntimeError('Missing completed prepare record')
        print('REUSE_PREP',json.loads((LOCAL/'fit_lists.json').read_text()),flush=True)
    jobs={a:train.spawn(a) for a in ('exact','quad','shuffled')};print('TRAIN_CALLS',{a:j.object_id for a,j in jobs.items()},flush=True)
    done={}
    for a,j in jobs.items():
        r=j.get();done[a]=r;(LOCAL/f'{a}_done.json').write_text(json.dumps(r,indent=2));print('DONE',a,r['artifacts'],flush=True)
    selection={a:{'step':r['artifacts']['selected']['step'],'sha256':r['artifacts']['selected']['sha256'],'validation':r['artifacts']['selected']['validation']} for a,r in done.items()}
    p=LOCAL/'selection.json';p.write_text(json.dumps(selection,indent=2));print('FROZEN_SELECTION',hashlib.sha256(p.read_bytes()).hexdigest(),selection,flush=True)
    sys.path.insert(0,str(ROOT));from word_energy.w2e import big
    _,idx,panel=big.load_panel();anchors=[idx[r['anchor']] for r in panel]
    jobs={a:rank.spawn(a,anchors) for a in ('baseline','exact','quad','shuffled')};print('RANK_CALLS',{a:j.object_id for a,j in jobs.items()},flush=True)
    for a,j in jobs.items():
        r=j.get();(LOCAL/f'{a}_rankings.json').write_text(json.dumps(r,indent=2))
    print('RANKINGS_READY',flush=True)

