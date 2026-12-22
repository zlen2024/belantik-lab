"""Download and evaluate the official X2Static BERT/RoBERTa tables on Modal."""
import json,sys
from pathlib import Path
import modal
ROOT=Path(__file__).resolve().parents[1];LOCAL=ROOT/'experiments/w2e/x2static_teacher_v1';BASE=Path('/results/x2static_teacher_v1')
VOCAB=ROOT/'experiments/w2e/corpus103/vocab150k.json';PREV=ROOT/'experiments/w2e/wikilex_v1';INIT=Path('/results/e1_rank_v1/exact/selected.npz')
image=(modal.Image.debian_slim(python_version='3.11')
       .pip_install('torch==2.6.0+cpu',extra_index_url='https://download.pytorch.org/whl/cpu')
       .pip_install('numpy==1.26.4','requests==2.32.3')
       .env({'OPENBLAS_NUM_THREADS':'8','OMP_NUM_THREADS':'8','MKL_NUM_THREADS':'8'})
       .add_local_file(ROOT/'word_energy/__init__.py','/root/word_energy/__init__.py')
       .add_local_file(ROOT/'word_energy/w2e/__init__.py','/root/word_energy/w2e/__init__.py')
       .add_local_file(ROOT/'word_energy/w2e/x2static_teacher.py','/root/word_energy/w2e/x2static_teacher.py')
       .add_local_file(LOCAL/'screen_input.npz','/input/screen_input.npz')
       .add_local_file(VOCAB,'/input/vocab.json'))
volume=modal.Volume.from_name('word2energy-wt103-scale');app=modal.App('wordenergy-x2static-teacher')
@app.function(image=image,cpu=8,memory=16384,timeout=3600,retries=0,volumes={'/results':volume})
def screen(model):
    from word_energy.w2e import x2static_teacher as X
    volume.reload();out=BASE/model;out.mkdir(parents=True,exist_ok=True)
    return X.screen(model,out/'source.bin',Path('/input/vocab.json'),Path('/input/screen_input.npz'),INIT,out,volume.commit)
@app.function(image=image,cpu=8,memory=8192,timeout=600,retries=0,volumes={'/results':volume})
def history(model,anchors,expected):
    from word_energy.w2e import x2static_teacher as X
    volume.reload();out=BASE/model;return X.historical(model,out/'vectors.npz',anchors,expected,out,volume.commit)

@app.local_entrypoint()
def main(resume:bool=False):
    LOCAL.mkdir(parents=True,exist_ok=True);sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
    import numpy as np
    from word_energy.w2e import x2static_teacher as X,wikilex as W
    from w2e_eval_wikilex_v2 import family_clusters
    from w2e_eval_plan_a import ci
    models=list(X.MODELS)
    jobs={m:screen.spawn(m) for m in models if not (resume and (LOCAL/f'{m}_screen.json').exists())};print('SCREEN_CALLS',{m:j.object_id for m,j in jobs.items()},flush=True)
    for m,j in jobs.items():
        r=j.get();(LOCAL/f'{m}_screen.json').write_text(json.dumps(r,indent=2));print('SCREEN_DONE',m,r['coverage'],r['seconds'],flush=True)
    data=W.load_stage(PREV/'wikilex_pairs.npz');q=data['val_anchors'];gold={int(a):set() for a in q}
    for a,b in data['val_pos']:gold[int(a)].add(int(b))
    clusters=family_clusters(data)
    v1=np.mean([json.loads((PREV/f'exact_{s}_done.json').read_text())['history'][-1]['validation']['rr'] for s in (17,29,43)],axis=0)
    validation={}
    def scores(ranks,gold,anchors):
        rr=[];hits=[]
        for a,r in zip(anchors,ranks):
            if r:assert len(r)==10 and len(set(r))==10 and int(a) not in r
            ranks_hit=[j+1 for j,b in enumerate(r) if b in gold[int(a)]]
            rr.append(1/min(ranks_hit) if ranks_hit else 0.);hits.append(bool(ranks_hit))
        return {'MRR10':float(np.mean(rr)),'hit_count':int(sum(hits)),'rr':rr}
    for m in models:
        r=json.loads((LOCAL/f'{m}_screen.json').read_text());assert r['validation_anchors']==q.tolist()
        validation[m]={k:scores(r[k],gold,q) for k in ('native','hybrid')}
        validation[m]['hybrid_vs_v1']=ci(np.asarray(validation[m]['hybrid']['rr'])-v1,clusters)
        print('VAL',m,{k:v['MRR10'] for k,v in validation[m].items() if k in ('native','hybrid')},validation[m]['hybrid_vs_v1'],flush=True)
    chosen=max(models,key=lambda m:(validation[m]['hybrid']['MRR10'],-models.index(m)))
    source=json.loads((LOCAL/f'{chosen}_screen.json').read_text());selection={'chosen':chosen,'vector_sha256':source['vector_sha256'],'validation':validation,
       'v1_validation_MRR10':float(v1.mean()),'val_gate':validation[chosen]['hybrid_vs_v1']['L95']>0}
    p=LOCAL/'selection.json';p.write_text(json.dumps(selection,indent=2));print('SELECTION',X.sha(p),chosen,selection['val_gate'],flush=True)
    # The chosen teacher is frozen by lexical validation, before reading historical development.
    from word_energy.w2e import big,r0
    _,idx,panel=big.load_panel();anchors=[idx[r['anchor']] for r in panel];gold={idx[r['anchor']]:set(idx[w] for w in r['gold_in_vocab']) for r in panel}
    j=history.spawn(chosen,anchors,selection['vector_sha256']);r=j.get();(LOCAL/'historical.json').write_text(json.dumps(r,indent=2));assert r['anchors']==anchors
    result={k:scores(r[k],gold,anchors) for k in ('native','hybrid')}
    result['teacher']=chosen;result['teacher_sha256']=selection['vector_sha256'];result['selection_sha256']=X.sha(p);result['val_gate']=selection['val_gate']
    result['distill_gate']=bool(selection['val_gate'] and result['hybrid']['MRR10']>=.5)
    (LOCAL/'evaluation.json').write_text(json.dumps(result,indent=2));print('HISTORICAL',chosen,{k:result[k]['MRR10'] for k in ('native','hybrid')},'DISTILL_GATE',result['distill_gate'],flush=True)
