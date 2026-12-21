"""Run a frozen target-aware lexical substitution teacher on Modal."""
import json,sys
from pathlib import Path
import modal
ROOT=Path(__file__).resolve().parents[1];LOCAL=ROOT/'experiments/w2e/lexsub_teacher_v1';BASE=Path('/results/lexsub_teacher_v1')
LEX=ROOT/'experiments/w2e/wikilex_v1';PREV=ROOT/'experiments/w2e/x2static_teacher_v1';VOCAB=ROOT/'experiments/w2e/corpus103/vocab150k.json'
NEIGHBORS=Path('/results/wikilex_context_v1/inputs/neighbors.npy');VECTORS=Path('/results/x2static_teacher_v1/roberta/vectors.npz')
image=(modal.Image.debian_slim(python_version='3.11').pip_install('vllm==0.8.5','transformers==4.51.3','huggingface_hub==0.31.2','numpy==1.26.4')
       .env({'OPENBLAS_NUM_THREADS':'8','OMP_NUM_THREADS':'8','MKL_NUM_THREADS':'8','HF_HUB_DISABLE_XET':'1','VLLM_WORKER_MULTIPROC_METHOD':'spawn'})
       .add_local_file(ROOT/'word_energy/__init__.py','/root/word_energy/__init__.py')
       .add_local_file(ROOT/'word_energy/w2e/__init__.py','/root/word_energy/w2e/__init__.py')
       .add_local_file(ROOT/'word_energy/w2e/lexsub_teacher.py','/root/word_energy/w2e/lexsub_teacher.py')
       .add_local_file(LOCAL/'screen_input.npz','/input/screen_input.npz')
       .add_local_file(VOCAB,'/input/vocab.json'))
volume=modal.Volume.from_name('word2energy-wt103-scale');cache=modal.Volume.from_name('wordenergy-lexsub-modelcache',create_if_missing=True)
app=modal.App('wordenergy-lexsub-teacher')
@app.function(image=image,gpu='L4',cpu=8,memory=32768,timeout=2400,retries=0,volumes={'/results':volume,'/models':cache})
def teacher(queries,scope):
    from word_energy.w2e import lexsub_teacher as T
    volume.reload();cache.reload()
    out=BASE;existing=out/f'{scope}.json'
    if existing.exists():
        r=json.loads(existing.read_text())
        if r['queries']!=queries or r['revision']!=T.REVISION or r['vector_sha256']!=T.VECTOR_SHA or r['neighbor_sha256']!=T.NEIGHBOR_SHA:raise RuntimeError('Cached teacher mismatch')
        return r
    return T.evaluate_queries(queries,scope,Path('/input/screen_input.npz'),NEIGHBORS,VECTORS,Path('/input/vocab.json'),Path('/models'),out,volume.commit,cache.commit)
@app.local_entrypoint()
def main(resume:bool=False):
    LOCAL.mkdir(parents=True,exist_ok=True);sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
    import numpy as np
    from word_energy.w2e import lexsub_teacher as T,wikilex as W
    from w2e_eval_wikilex_v2 import family_clusters
    from w2e_eval_plan_a import ci
    screen=T.inputs(LOCAL/'screen_input.npz');q=screen['val_anchors']
    if not (resume and (LOCAL/'validation.json').exists()):
        j=teacher.spawn(q.tolist(),'validation');print('TEACHER_VAL_CALL',j.object_id,flush=True)
        result=j.get();(LOCAL/'validation.json').write_text(json.dumps(result,indent=2))
    else:result=json.loads((LOCAL/'validation.json').read_text())
    assert result['queries']==q.tolist();data=W.load_stage(LEX/'wikilex_pairs.npz')
    gold={int(a):set() for a in q}
    for a,b in data['val_pos']:gold[int(a)].add(int(b))
    clusters=family_clusters(data)
    v1=np.mean([json.loads((LEX/f'exact_{s}_done.json').read_text())['history'][-1]['validation']['rr'] for s in (17,29,43)],axis=0)
    base=np.asarray(json.loads((PREV/'selection.json').read_text())['validation']['roberta']['hybrid']['rr'])
    def score(rows,gold,q):
        rr=[];hits=[]
        for a,r in zip(q,rows):
            assert len(set(r))==len(r) and int(a) not in r
            h=[j+1 for j,b in enumerate(r[:10]) if b in gold[int(a)]]
            rr.append(1/min(h) if h else 0.);hits.append(bool(h))
        return {'MRR10':float(np.mean(rr)),'hit_count':int(sum(hits)),'rr':rr}
    val={a:score(result['ranks'][a],gold,q) for a in T.ARMS}
    val['bare_pure']=score(result['generated']['bare'],gold,q);val['context_pure']=score(result['generated']['context'],gold,q)
    val['static']=score(result['baseline'],gold,q)
    for a in T.ARMS:
        rr=np.asarray(val[a]['rr']);val[a]['vs_v1']=ci(rr-v1,clusters);val[a]['vs_static']=ci(rr-base,clusters)
        print('VAL',a,val[a]['MRR10'],val[a]['hit_count'],val[a]['vs_static'],flush=True)
    chosen=max(T.ARMS,key=lambda a:(val[a]['MRR10'],-T.ARMS.index(a)))
    selection={'chosen':chosen,'val_gate':val[chosen]['vs_v1']['L95']>0,'validation':val,'model_id':T.MODEL_ID,'revision':T.REVISION,'rank_digest':result['rank_digest']}
    p=LOCAL/'selection.json';p.write_text(json.dumps(selection,indent=2));print('SELECTION',T.sha(p),chosen,flush=True)
    # Historical identities are requested only after validation-based selection; no gold leaves local.
    from word_energy.w2e import big,r0
    _,idx,panel=big.load_panel();remap={int(w):i for i,w in enumerate(screen['ids'])}
    hq=[remap[idx[r['anchor']]] for r in panel];hgold={a:{remap[idx[w]] for w in r['gold_in_vocab'] if idx[w] in remap} for a,r in zip(hq,panel)}
    if not (resume and (LOCAL/'historical.json').exists()):
        j=teacher.spawn(hq,'historical');print('TEACHER_HIST_CALL',j.object_id,flush=True);hist=j.get();(LOCAL/'historical.json').write_text(json.dumps(hist,indent=2))
    else:hist=json.loads((LOCAL/'historical.json').read_text())
    assert hist['queries']==hq
    primary=score(hist['ranks'][chosen],hgold,hq);stat=score(hist['baseline'],hgold,hq)
    compare=ci(np.asarray(primary['rr'])-np.asarray(stat['rr']),r0.clusters(panel))
    evaluated={'chosen':chosen,'primary':primary,'static':stat,'paired_vs_static':compare,'selection_sha256':T.sha(p),'val_gate':selection['val_gate'],'distill_gate':bool(selection['val_gate'] and primary['MRR10']>=.5)}
    (LOCAL/'evaluation.json').write_text(json.dumps(evaluated,indent=2));print('HISTORICAL',chosen,primary['MRR10'],primary['hit_count'],'DISTILL_GATE',evaluated['distill_gate'],flush=True)
