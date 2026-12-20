"""Train two independent WT103 Word2Vec members, encode and rank without teachers."""
import json
import sys
from pathlib import Path
import modal

ROOT=Path(__file__).resolve().parents[1]
LOCAL=ROOT/'experiments/w2e/ising_ensemble_v1'
PREV=ROOT/'experiments/w2e/joint_distill_v1'
VOCAB=ROOT/'experiments/w2e/corpus103/vocab150k.json'
BASE=Path('/results/ising_ensemble_v1')
volume=modal.Volume.from_name('word2energy-wt103-scale')
app=modal.App('word2energy-ising-ensemble')
source=ROOT/'word_energy/w2e/ising_ensemble.py'
training_image=(modal.Image.debian_slim(python_version='3.13')
    .pip_install('gensim==4.4.0','numpy==2.5.4','scipy==1.18.1')
    .env({'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'})
    .add_local_file(source,'/root/ising_ensemble.py')
    .add_local_file(VOCAB,'/input/vocab.json')
    .add_local_file(LOCAL/'train.txt.gz','/input/train.txt.gz'))
image=(modal.Image.from_id('im-XBsJotZ03hrX4GP5jLMTWO')
       .env({'OPENBLAS_NUM_THREADS':'4','OMP_NUM_THREADS':'4','MKL_NUM_THREADS':'4'})
       .add_local_file(source,'/root/ising_ensemble.py'))
teacher_image=image.add_local_file(PREV/'teacher_vectors.npz','/input/teacher_vectors.npz')

@app.function(image=training_image,cpu=8,memory=12288,timeout=3600,retries=0,volumes={'/results':volume})
def train(seed:int):
    import gzip,shutil,time,os
    import numpy as np
    import gensim
    from gensim.models import Word2Vec
    from gensim.models.callbacks import CallbackAny2Vec
    import ising_ensemble as E
    if seed not in (29,43):raise ValueError('Seed not frozen')
    volume.reload()
    out=BASE/f'seed{seed}';out.mkdir(parents=True,exist_ok=True)
    if (out/'done.json').exists():
        d=json.loads((out/'done.json').read_text())
        if E.sha(out/'vectors.npz')!=d['sha256']:raise RuntimeError('Completed artifact mismatch')
        return d
    path=Path('/tmp/w2e_train.txt')
    with gzip.open('/input/train.txt.gz','rb') as inp,path.open('wb') as f:shutil.copyfileobj(inp,f,1024*1024)
    if E.sha(path)!=E.CORPUS_SHA:raise RuntimeError('Training corpus mismatch')
    class Progress(CallbackAny2Vec):
        epoch=0
        def on_epoch_end(self,model):
            self.epoch+=1
            print(f'SEED {seed} EPOCH {self.epoch}/5',flush=True)
    cfg=dict(vector_size=300,sg=1,hs=0,negative=5,ns_exponent=.75,window=5,shrink_windows=True,
             min_count=5,sample=.001,alpha=.025,min_alpha=.0001,epochs=5,seed=seed,workers=6)
    started=time.monotonic()
    model=Word2Vec(**cfg)
    model.build_vocab(corpus_file=str(path))
    print('VOCAB',seed,len(model.wv),model.corpus_total_words,flush=True)
    if model.corpus_total_words!=80315054:raise RuntimeError('Unexpected corpus token count')
    effective,seen=model.train(corpus_file=str(path),total_examples=model.corpus_count,total_words=model.corpus_total_words,
                               epochs=cfg['epochs'],callbacks=[Progress()])
    vocab=json.loads(Path('/input/vocab.json').read_text())
    ids=np.asarray([i for i,w in enumerate(vocab) if w in model.wv],dtype=np.int32)
    vec=E.normalize(model.wv[[vocab[i] for i in ids]])
    file=out/'vectors.npz';np.savez(file,ids=ids,vectors=vec)
    result={'seed':seed,'config':cfg,'gensim':gensim.__version__,'numpy':np.__version__,'seconds':time.monotonic()-started,
            'sha256':E.sha(file),'corpus_sha256':E.CORPUS_SHA,'common':len(ids),'vocab':len(model.wv),
            'effective_words':effective,'observed_words':seen,'cpu_count':os.cpu_count()}
    (out/'done.json').write_text(json.dumps(result,indent=2));volume.commit();return result


def load_members():
    import numpy as np
    import ising_ensemble as E
    files=[Path('/input/teacher_vectors.npz')]+[BASE/f'seed{s}'/'vectors.npz' for s in (29,43)]
    members=[]
    for i,p in enumerate(files):
        expected=E.TEACHER_SHA if i==0 else json.loads((p.parent/'done.json').read_text())['sha256']
        if E.sha(p)!=expected:raise RuntimeError('Teacher artifact mismatch')
        with np.load(p,allow_pickle=False) as f:ids,rows=f['ids'],f['vectors']
        if not np.all(np.diff(ids)>0) or rows.shape!=(len(ids),300):raise RuntimeError('Invalid teacher rows')
        members.append((ids,rows))
    ids=members[0][0]
    for member_ids,_ in members[1:]:ids=np.intersect1d(ids,member_ids,assume_unique=True)
    rows=[x[np.searchsorted(i,ids)] for i,x in members]
    for x in rows:
        if np.max(np.abs(np.linalg.norm(x.astype(np.float64),axis=1)-1))>2e-6:raise RuntimeError('Non-unit coordinates')
    return ids,rows

@app.function(image=teacher_image,cpu=4,memory=8192,timeout=900,retries=0,volumes={'/results':volume})
def assemble():
    import numpy as np
    import ising_ensemble as E
    volume.reload()
    ids,rows=load_members();x=np.concatenate(rows,axis=1);f=E.encode(x)
    if f.shape!=(len(ids),900):raise RuntimeError('Bad student shape')
    path=BASE/'student.npz';np.savez(path,ids=ids,fields=f)
    graph=E.layout();(BASE/'graph.json').write_text(json.dumps(graph))
    result={'student_sha256':E.sha(path),'common':len(ids),'missing':150000-len(ids),'shape':list(f.shape),
            'min_field':float(f.min()),'max_field':float(f.max()),'c':E.C,'seeds':E.SEEDS,'graph_span':graph['span'],
            'max_degree':0,'graph_sha256':E.sha(BASE/'graph.json')}
    (BASE/'manifest.json').write_text(json.dumps(result,indent=2));volume.commit();return result

@app.function(image=image,gpu='L4',cpu=4,memory=8192,timeout=1200,retries=0,volumes={'/results':volume})
def rank_student(anchors:list[int]):
    import numpy as np
    import jax
    import jax.numpy as jnp
    import ising_ensemble as E
    volume.reload()
    manifest=json.loads((BASE/'manifest.json').read_text());path=BASE/'student.npz'
    if E.sha(path)!=manifest['student_sha256']:raise RuntimeError('Student checkpoint mismatch')
    with np.load(path,allow_pickle=False) as f:ids,fields=f['ids'],f['fields']
    h=jnp.asarray(fields)
    # log cosh without subtracting log(2) per coordinate, avoids cancellation near zero.
    def lc(x):return jnp.log1p(2*jnp.sinh(x*.5)**2)
    sums=jnp.sum(lc(h),axis=-1)
    @jax.jit
    def score(i):
        a=h[i];return jnp.sum(lc((a+h)*.5),axis=-1)-.5*(sums[i]+sums)
    probes=np.random.default_rng(29043).choice(len(ids),3,replace=False)
    for i in probes:
        s=np.asarray(score(i)).copy();s[i]=-np.inf
        gpu=np.lexsort((ids,-s))[:10];cpu=E.rank_fields(fields,int(i))
        if not np.array_equal(gpu,cpu):raise RuntimeError('GPU ranking parity failed')
    find={int(w):i for i,w in enumerate(ids)};rankings=[]
    for a in anchors:
        if a not in find:rankings.append([]);continue
        i=find[a];s=np.asarray(score(i)).copy();s[i]=-np.inf
        rankings.append(ids[np.lexsort((ids,-s))[:10]].tolist())
    return {'anchors':anchors,'student':rankings,'gpu_cpu_probe_parity':True,'student_sha256':manifest['student_sha256']}

@app.function(image=teacher_image,cpu=4,memory=8192,timeout=900,retries=0,volumes={'/results':volume})
def rank_teachers(anchors:list[int]):
    import numpy as np
    volume.reload();ids,rows=load_members()
    find={int(w):i for i,w in enumerate(ids)}
    valid=np.asarray([i for i,a in enumerate(anchors) if a in find]);query=[find[anchors[i]] for i in valid]
    all_scores=[r[query]@r.T for r in rows]
    result={'anchors':anchors}
    for name,s in zip(('seed17','seed29','seed43','ensemble'),all_scores+[sum(all_scores)/3]):
        rankings=[[] for _ in anchors]
        for i,q in enumerate(query):
            score=s[i].copy();score[q]=-np.inf
            rankings[valid[i]]=ids[np.lexsort((ids,-score))[:10]].tolist()
        result[name]=rankings
    return result

@app.local_entrypoint()
def main():
    LOCAL.mkdir(parents=True,exist_ok=True)
    calls={s:train.spawn(s) for s in (29,43)}
    print('TRAIN_CALLS', {s:c.object_id for s,c in calls.items()},flush=True)
    for s,c in calls.items():
        result=c.get();(LOCAL/f'seed{s}_done.json').write_text(json.dumps(result,indent=2))
        print('TRAIN_DONE',s,json.dumps(result),flush=True)
    m=assemble.remote();(LOCAL/'manifest.json').write_text(json.dumps(m,indent=2));print('ASSEMBLED',m,flush=True)
    sys.path.insert(0,str(ROOT));from word_energy.w2e import big
    _,idx,panel=big.load_panel();anchors=[idx[r['anchor']] for r in panel]
    s=rank_student.spawn(anchors);t=rank_teachers.spawn(anchors)
    print('RANK_CALLS',s.object_id,t.object_id,flush=True)
    (LOCAL/'student_rankings.json').write_text(json.dumps(s.get(),indent=2))
    (LOCAL/'teacher_rankings.json').write_text(json.dumps(t.get(),indent=2))
    print('RANKINGS_READY',flush=True)

