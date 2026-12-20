"""Run bounded Wide scale training and score after train-only selection."""
import json,sys,hashlib
from pathlib import Path
import modal
ROOT=Path(__file__).resolve().parents[1]
LOCAL=ROOT/'experiments/w2e/e1_scale_v1'
BASE=Path('/results/e1_scale_v1')
OLD=Path('/results/e1_direct_v1/inputs')
E1=Path('/results/ising_ensemble_v1/student.npz')
WIDE=Path('/results/e1_direct_v1/wide/student.npz')
image=(modal.Image.from_id('im-XBsJotZ03hrX4GP5jLMTWO')
       .env({'OPENBLAS_NUM_THREADS':'4','OMP_NUM_THREADS':'4','MKL_NUM_THREADS':'4'})
       .add_local_file(ROOT/'word_energy/__init__.py','/root/word_energy/__init__.py')
       .add_local_dir(ROOT/'word_energy/w2e','/root/word_energy/w2e',ignore=['**/__pycache__/**']))
volume=modal.Volume.from_name('word2energy-wt103-scale')
app=modal.App('word2energy-e1-wide-scale')

@app.function(image=image,cpu=8,memory=24576,timeout=900,retries=0,volumes={'/results':volume})
def prepare():
    from word_energy.w2e import e1_scale as S
    volume.reload();return S.make_diverse_lists(OLD,WIDE,BASE/'inputs',volume.commit)

@app.function(image=image,gpu='L4',cpu=4,memory=12288,timeout=900,retries=0,volumes={'/results':volume})
def train(arm):
    from word_energy.w2e import e1_scale as S
    volume.reload();return S.train(OLD,E1,WIDE,BASE/'inputs',arm,BASE/arm,volume.commit)

@app.function(image=image,gpu='L4',cpu=4,memory=8192,timeout=900,retries=0,volumes={'/results':volume})
def rank(arm,labels,anchors):
    import numpy as np
    import jax
    import jax.numpy as jnp
    from word_energy.w2e import e1_direct as D,ising_ensemble as E
    volume.reload();done=json.loads((BASE/arm/'done.json').read_text());results={};prev=None
    @jax.jit
    def score(h,i):return D.stable(h[i],h)
    for label in labels:
        path=BASE/arm/f'{label}.npz';meta=done['artifacts'][label]
        if E.sha(path)!=meta['sha256']:raise RuntimeError('Checkpoint identity failed')
        if prev is not None and meta['step']==prev['step']:
            results[label]={**prev,'checkpoint_sha256':meta['sha256']};continue
        with np.load(path,allow_pickle=False) as f:ids,fields=f['ids'],f['fields']
        h=jnp.asarray(fields)
        probes=np.random.default_rng(4814).choice(len(ids),3,replace=False)
        for i in probes:
            s=np.asarray(score(h,i)).copy();s[i]=-np.inf
            if not np.array_equal(np.lexsort((ids,-s))[:10],E.rank_fields(fields,int(i))):raise RuntimeError('GPU CPU ranking mismatch')
        find={int(w):i for i,w in enumerate(ids)};rankings=[]
        for a in anchors:
            if a not in find:rankings.append([]);continue
            i=find[a];s=np.asarray(score(h,i)).copy();s[i]=-np.inf;rankings.append(ids[np.lexsort((ids,-s))[:10]].tolist())
        prev={'student':rankings,'checkpoint_sha256':meta['sha256'],'step':meta['step'],'gpu_cpu_probe_parity':True};results[label]=prev
    result={'arm':arm,'anchors':anchors,'results':results}
    (BASE/arm/'rankings.json').write_text(json.dumps(result));volume.commit();return result

@app.local_entrypoint()
def main():
    LOCAL.mkdir(parents=True,exist_ok=True)
    prep=prepare.spawn();jobs={a:train.spawn(a) for a in ('legacy','legacy_quad')}
    print('PREP_CALL',prep.object_id,'TRAIN_CALLS',{a:j.object_id for a,j in jobs.items()},flush=True)
    errors={}
    try:
        report=prep.get();(LOCAL/'diverse.json').write_text(json.dumps(report,indent=2));print('DIVERSE_READY',report,flush=True)
        more={a:train.spawn(a) for a in ('diverse','diverse_quad')};jobs.update(more);print('TRAIN_CALLS',{a:j.object_id for a,j in more.items()},flush=True)
    except Exception as e:errors['prepare']=repr(e);print('DIVERSE_FAILED',repr(e),flush=True)
    done={}
    for a,j in jobs.items():
        try:
            result=j.get();done[a]=result;(LOCAL/f'{a}_done.json').write_text(json.dumps(result,indent=2));print('DONE',a,result['artifacts'],flush=True)
        except Exception as e:errors[a]=repr(e);print('TRAIN_FAILED',a,repr(e),flush=True)
    if not done:raise RuntimeError('All training failed')
    base=next(iter(done.values()))['history'][0]['val_kl']
    if any(abs(r['history'][0]['val_kl']-base)>1e-8 for r in done.values()):raise RuntimeError('Proxy baseline mismatch')
    def choose(arms):return min(['wide_start',*[a for a in arms if a in done]],key=lambda a:base if a=='wide_start' else done[a]['artifacts']['selected']['val_kl'])
    choice={'exact':choose(('legacy','diverse')),'control':choose(('legacy_quad','diverse_quad')),'baseline_proxy':base,
            'val':{a:r['artifacts']['selected']['val_kl'] for a,r in done.items()},'errors':errors}
    p=LOCAL/'selection.json';p.write_text(json.dumps(choice,indent=2));print('SELECTION',choice,hashlib.sha256(p.read_bytes()).hexdigest(),flush=True)
    sys.path.insert(0,str(ROOT));from word_energy.w2e import big
    _,idx,panel=big.load_panel();anchors=[idx[r['anchor']] for r in panel]
    jobs={a:rank.spawn(a,['selected'] if a.endswith('_quad') else ['selected','last'],anchors) for a in done}
    print('RANK_CALLS',{a:j.object_id for a,j in jobs.items()},flush=True)
    for a,j in jobs.items():
        result=j.get();(LOCAL/f'{a}_rankings.json').write_text(json.dumps(result,indent=2))
    print('RANKINGS_READY',flush=True)
