"""Run frozen masked-frame ranking objective and rank selected+last fields."""
import hashlib,json,sys
from pathlib import Path
import modal
ROOT=Path(__file__).resolve().parents[1]
LOCAL=ROOT/'experiments/w2e/e1_rank_v1';BASE=Path('/results/e1_rank_v1')
OLD=Path('/results/e1_direct_v1/inputs');DIVERSE=Path('/results/e1_scale_v1/inputs');WIDE=Path('/results/e1_direct_v1/wide/student.npz')
VOCAB=ROOT/'experiments/w2e/corpus103/vocab150k.json';CORPUS=ROOT/'experiments/w2e/ising_ensemble_v1/train.txt.gz'
image=(modal.Image.from_id('im-XBsJotZ03hrX4GP5jLMTWO')
       .env({'OPENBLAS_NUM_THREADS':'4','OMP_NUM_THREADS':'4','MKL_NUM_THREADS':'4'})
       .add_local_file(ROOT/'word_energy/__init__.py','/root/word_energy/__init__.py')
       .add_local_dir(ROOT/'word_energy/w2e','/root/word_energy/w2e',ignore=['**/__pycache__/**']))
corpus_image=image.add_local_file(CORPUS,'/input/train.txt.gz').add_local_file(VOCAB,'/input/vocab.json')
volume=modal.Volume.from_name('word2energy-wt103-scale');app=modal.App('word2energy-e1-frame-rank')

@app.function(image=corpus_image,cpu=8,memory=32768,timeout=1800,retries=0,volumes={'/results':volume})
def prepare():
    from word_energy.w2e import e1_rank as R
    volume.reload();return R.prepare(Path('/input/train.txt.gz'),json.loads(Path('/input/vocab.json').read_text()),OLD,DIVERSE,WIDE,BASE/'inputs',volume.commit)

@app.function(image=image,gpu='L4',cpu=4,memory=12288,timeout=900,retries=0,volumes={'/results':volume})
def train(arm):
    from word_energy.w2e import e1_rank as R
    volume.reload();return R.train(OLD,DIVERSE,WIDE,BASE/'inputs',arm,BASE/arm,volume.commit)

@app.function(image=image,gpu='L4',cpu=4,memory=8192,timeout=900,retries=0,volumes={'/results':volume})
def rank(arm,anchors):
    import numpy as np
    import jax
    import jax.numpy as jnp
    from word_energy.w2e import e1_direct as D,e1_rank as R,ising_ensemble as E
    volume.reload();ids,_,old,_,queries,c,_,_=R.inputs(OLD,DIVERSE,WIDE)
    find={int(w):i for i,w in enumerate(ids)};lookup={int(w):i for i,w in enumerate(queries)}
    if arm=='wide':meta={'selected':{'step':0,'sha256':R.S.WIDE_SHA}};paths={'selected':WIDE}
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
        with np.load(path,allow_pickle=False) as f:fields=f['fields']
        h=jnp.asarray(fields)
        for probe in np.random.default_rng(4822).choice(len(ids),3,replace=False):
            s=np.asarray(score(h,probe)).copy();s[probe]=-np.inf
            if not np.array_equal(np.lexsort((ids,-s))[:10],E.rank_fields(fields,int(probe))):raise RuntimeError('GPU CPU rank mismatch')
        full=[];fixed=[]
        for a in anchors:
            if a not in find:full.append([]);fixed.append([]);continue
            i=find[a];s=np.asarray(score(h,i)).copy();s[i]=-np.inf
            full.append(ids[np.lexsort((ids,-s))[:10]].tolist())
            pool=c[lookup[i]] if i in lookup else old[i]
            fixed.append(ids[pool[np.lexsort((ids[pool],-s[pool]))[:10]]].tolist())
        prev={'step':m['step'],'checkpoint_sha256':m['sha256'],'full':full,'fixed':fixed};results[label]=prev
    result={'arm':arm,'anchors':anchors,'results':results}
    (BASE/f'{arm}_rankings.json').write_text(json.dumps(result));volume.commit();return result

@app.local_entrypoint()
def main():
    LOCAL.mkdir(parents=True,exist_ok=True)
    prep=prepare.spawn();print('PREP_CALL',prep.object_id,flush=True);manifest=prep.get()
    (LOCAL/'manifest.json').write_text(json.dumps(manifest,indent=2));print('MANIFEST',manifest,flush=True)
    if manifest['labels']['fit']['eligible']<100:
        print('NO_TRAINING insufficient FIT labels',flush=True);return
    jobs={a:train.spawn(a) for a in ('exact','quad')};print('TRAIN_CALLS',{a:j.object_id for a,j in jobs.items()},flush=True)
    done={}
    for a,j in jobs.items():
        result=j.get();done[a]=result;(LOCAL/f'{a}_done.json').write_text(json.dumps(result,indent=2));print('DONE',a,result['artifacts'],flush=True)
    selected={a:{'step':r['artifacts']['selected']['step'],'sha256':r['artifacts']['selected']['sha256'],'selection_mode':r['selection_mode'],'proxy':r['artifacts']['selected']['proxy']} for a,r in done.items()}
    p=LOCAL/'selection.json';p.write_text(json.dumps(selected,indent=2));print('SELECTION_SHA',hashlib.sha256(p.read_bytes()).hexdigest(),selected,flush=True)
    sys.path.insert(0,str(ROOT));from word_energy.w2e import big
    _,idx,panel=big.load_panel();anchors=[idx[r['anchor']] for r in panel]
    jobs={a:rank.spawn(a,anchors) for a in ('wide','exact','quad')};print('RANK_CALLS',{a:j.object_id for a,j in jobs.items()},flush=True)
    for a,j in jobs.items():
        result=j.get();(LOCAL/f'{a}_rankings.json').write_text(json.dumps(result,indent=2))
    print('RANKINGS_READY',flush=True)

