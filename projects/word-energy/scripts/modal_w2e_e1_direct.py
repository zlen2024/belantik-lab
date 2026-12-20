"""Run four prespecified E1 direct refinements and select by train proxy before rank."""
import json,sys
from pathlib import Path
import modal
ROOT=Path(__file__).resolve().parents[1]
LOCAL=ROOT/'experiments/w2e/e1_direct_v1'
BASE=Path('/results/e1_direct_v1')
INIT=Path('/results/ising_ensemble_v1/student.npz')
VOCAB=ROOT/'experiments/w2e/corpus103/vocab150k.json'
CORPUS=ROOT/'experiments/w2e/ising_ensemble_v1/train.txt.gz'
image=(modal.Image.from_id('im-XBsJotZ03hrX4GP5jLMTWO')
       .env({'OPENBLAS_NUM_THREADS':'4','OMP_NUM_THREADS':'4','MKL_NUM_THREADS':'4'})
       .add_local_file(ROOT/'word_energy/__init__.py','/root/word_energy/__init__.py')
       .add_local_dir(ROOT/'word_energy/w2e','/root/word_energy/w2e',ignore=['**/__pycache__/**']))
corpus_image=image.add_local_file(CORPUS,'/input/train.txt.gz').add_local_file(VOCAB,'/input/vocab.json')
volume=modal.Volume.from_name('word2energy-wt103-scale')
app=modal.App('word2energy-e1-direct')
ARMS=('adj','wide','adj_quad','wide_quad')

@app.function(image=image,gpu='L4',cpu=4,memory=8192,timeout=900,retries=0,volumes={'/results':volume})
def mine():
    from word_energy.w2e import e1_direct as D
    volume.reload();return D.mine(INIT,BASE/'inputs',volume.commit)

@app.function(image=corpus_image,cpu=8,memory=32768,timeout=1800,retries=0,volumes={'/results':volume})
def counts():
    from word_energy.w2e import e1_direct as D
    volume.reload();ids,_=D.checkpoint(INIT)
    return D.build_counts(Path('/input/train.txt.gz'),json.loads(Path('/input/vocab.json').read_text()),ids,BASE/'inputs',volume.commit)

@app.function(image=image,cpu=8,memory=24576,timeout=1200,retries=0,volumes={'/results':volume})
def target():
    from word_energy.w2e import e1_direct as D
    volume.reload();return D.prepare_targets(BASE/'inputs',volume.commit)

@app.function(image=image,gpu='L4',cpu=4,memory=12288,timeout=1200,retries=0,volumes={'/results':volume})
def train(arm):
    from word_energy.w2e import e1_direct as D
    volume.reload();return D.train(BASE/'inputs',INIT,arm,BASE/arm,volume.commit)

@app.function(image=image,gpu='L4',cpu=4,memory=8192,timeout=900,retries=0,volumes={'/results':volume})
def rank(arm,anchors):
    import numpy as np
    import jax
    import jax.numpy as jnp
    from word_energy.w2e import e1_direct as D,ising_ensemble as E
    volume.reload();path=BASE/arm/'student.npz';done=json.loads((BASE/arm/'done.json').read_text())
    if E.sha(path)!=done['checkpoint_sha256']:raise RuntimeError('Checkpoint identity failed')
    with np.load(path,allow_pickle=False) as f:ids,fields=f['ids'],f['fields']
    h=jnp.asarray(fields)
    @jax.jit
    def score(i):return D.stable(h[i],h)
    probes=np.random.default_rng(4803).choice(len(ids),3,replace=False)
    for i in probes:
        s=np.asarray(score(i)).copy();s[i]=-np.inf
        gpu=np.lexsort((ids,-s))[:10];cpu=E.rank_fields(fields,int(i))
        if not np.array_equal(gpu,cpu):raise RuntimeError('Exact ranking parity failure')
    find={int(w):i for i,w in enumerate(ids)};rankings=[]
    for a in anchors:
        if a not in find:rankings.append([]);continue
        i=find[a];s=np.asarray(score(i)).copy();s[i]=-np.inf;rankings.append(ids[np.lexsort((ids,-s))[:10]].tolist())
    result={'arm':arm,'anchors':anchors,'student':rankings,'gpu_cpu_probe_parity':True,'student_sha256':done['checkpoint_sha256']}
    (BASE/arm/'rankings.json').write_text(json.dumps(result));volume.commit();return result

@app.local_entrypoint()
def main():
    import hashlib
    LOCAL.mkdir(parents=True,exist_ok=True)
    a=mine.spawn();b=counts.spawn();print('PREP_CALLS',a.object_id,b.object_id,flush=True)
    for name,call in [('mined',a),('counts',b)]:
        data=call.get();(LOCAL/f'{name}.json').write_text(json.dumps(data,indent=2));print('PREP',name,data,flush=True)
    t=target.remote();(LOCAL/'targets.json').write_text(json.dumps(t,indent=2));print('TARGETS',t,flush=True)
    jobs={arm:train.spawn(arm) for arm in ARMS};print('TRAIN_CALLS',{arm:job.object_id for arm,job in jobs.items()},flush=True)
    results={}
    for arm,job in jobs.items():
        result=job.get();results[arm]=result;(LOCAL/f'{arm}_done.json').write_text(json.dumps(result,indent=2));print('DONE',arm,result,flush=True)
    base=results['adj']['val_initial']
    if any(abs(row['val_initial']-base)>1e-8 for row in results.values()):raise RuntimeError('Baseline val mismatch')
    def choose(arms):
        return min(['E1',*arms],key=lambda a:base if a=='E1' else results[a]['val_final'])
    choice={'exact':choose(('adj','wide')),'control':choose(('adj_quad','wide_quad')),'initial_val':base,
            'val':{a:r['val_final'] for a,r in results.items()}}
    p=LOCAL/'selection.json';p.write_text(json.dumps(choice,indent=2));print('SELECTION_SHA',hashlib.sha256(p.read_bytes()).hexdigest(),choice,flush=True)
    sys.path.insert(0,str(ROOT));from word_energy.w2e import big
    _,idx,panel=big.load_panel();anchors=[idx[r['anchor']] for r in panel]
    jobs={arm:rank.spawn(arm,anchors) for arm in ARMS};print('RANK_CALLS',{arm:job.object_id for arm,job in jobs.items()},flush=True)
    for arm,job in jobs.items():
        result=job.get();(LOCAL/f'{arm}_rankings.json').write_text(json.dumps(result,indent=2))
    print('RANKINGS_READY',flush=True)
