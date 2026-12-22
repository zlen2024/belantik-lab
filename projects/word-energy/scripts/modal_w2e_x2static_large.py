"""Predeclared larger X2Static teacher screen, same evaluation as release 12-layer."""
import json,sys
from pathlib import Path
import modal
ROOT=Path(__file__).resolve().parents[1];LOCAL=ROOT/'experiments/w2e/x2static_large_v1';BASE=Path('/results/x2static_large_v1')
PREV=ROOT/'experiments/w2e/x2static_teacher_v1';LEX=ROOT/'experiments/w2e/wikilex_v1'
VOCAB=ROOT/'experiments/w2e/corpus103/vocab150k.json';INIT=Path('/results/e1_rank_v1/exact/selected.npz')
image=(modal.Image.from_id('im-GnEpmnt46UctKoqwwPcim6')
       .add_local_file(ROOT/'word_energy/__init__.py','/root/word_energy/__init__.py')
       .add_local_file(ROOT/'word_energy/w2e/__init__.py','/root/word_energy/w2e/__init__.py')
       .add_local_file(ROOT/'word_energy/w2e/x2static_teacher.py','/root/word_energy/w2e/x2static_teacher.py')
       .add_local_file(PREV/'screen_input.npz','/input/screen_input.npz')
       .add_local_file(VOCAB,'/input/vocab.json'))
volume=modal.Volume.from_name('word2energy-wt103-scale');app=modal.App('wordenergy-x2static-large')
@app.function(image=image,cpu=8,memory=20480,timeout=3600,retries=0,volumes={'/results':volume})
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
    models=list(X.LARGE_MODELS)
    jobs={m:screen.spawn(m) for m in models if not (resume and (LOCAL/f'{m}_screen.json').exists())};print('SCREEN_CALLS',{m:j.object_id for m,j in jobs.items()},flush=True)
    for m,j in jobs.items():
        r=j.get();(LOCAL/f'{m}_screen.json').write_text(json.dumps(r,indent=2));print('SCREEN_DONE',m,r['coverage'],r['seconds'],flush=True)
    data=W.load_stage(LEX/'wikilex_pairs.npz');q=data['val_anchors'];gold={int(a):set() for a in q}
    for a,b in data['val_pos']:gold[int(a)].add(int(b))
    clusters=family_clusters(data);v1=np.mean([json.loads((LEX/f'exact_{s}_done.json').read_text())['history'][-1]['validation']['rr'] for s in (17,29,43)],axis=0)
    base=json.loads((PREV/'selection.json').read_text())['validation']['roberta']['hybrid']['rr']
    validation={};coverage={}
    def scores(ranks,gold,anchors):
        rr=[];hits=[]
        for a,r in zip(anchors,ranks):
            if r:assert len(r)==10 and len(set(r))==10 and int(a) not in r
            rank_hits=[j+1 for j,b in enumerate(r) if b in gold[int(a)]]
            rr.append(1/min(rank_hits) if rank_hits else 0.);hits.append(bool(rank_hits))
        return {'MRR10':float(np.mean(rr)),'hit_count':int(sum(hits)),'rr':rr}
    for m in models:
        r=json.loads((LOCAL/f'{m}_screen.json').read_text());assert r['validation_anchors']==q.tolist()
        validation[m]={k:scores(r[k],gold,q) for k in ('native','hybrid')}
        rr=np.asarray(validation[m]['hybrid']['rr']);validation[m]['hybrid_vs_v1']=ci(rr-v1,clusters)
        validation[m]['hybrid_vs_roberta12']=ci(rr-np.asarray(base),clusters)
        covered=np.unpackbits(np.frombuffer(bytes.fromhex(r['covered_bits']),dtype=np.uint8))[:len(data['fit_allowed'])].astype(bool)
        assert int(covered.sum())==r['coverage']['all'];pairs=data['val_pos'];both=covered[pairs[:,0]]&covered[pairs[:,1]]
        coverage[m]={'val_pairs_covered':int(both.sum()),'val_gold_pairs':len(pairs),'anchors_with_native_gold':len(set(pairs[both,0]))}
        print('VAL',m,{k:v['MRR10'] for k,v in validation[m].items() if k in ('native','hybrid')},validation[m]['hybrid_vs_roberta12'],flush=True)
    chosen=max(models,key=lambda m:(validation[m]['hybrid']['MRR10'],-models.index(m)))
    hashes={m:json.loads((LOCAL/f'{m}_screen.json').read_text())['vector_sha256'] for m in models}
    selection={'chosen_by_validation':chosen,'hashes':hashes,'validation':validation,'coverage':coverage,'v1_validation_MRR10':float(v1.mean()),'roberta12_validation_MRR10':float(np.mean(base))}
    p=LOCAL/'selection.json';p.write_text(json.dumps(selection,indent=2));print('SELECTION',X.sha(p),chosen,flush=True)
    from word_energy.w2e import big,r0
    _,idx,panel=big.load_panel();anchors=[idx[r['anchor']] for r in panel];gold={idx[r['anchor']]:set(idx[w] for w in r['gold_in_vocab']) for r in panel}
    jobs={m:history.spawn(m,anchors,hashes[m]) for m in models};results={}
    old=np.asarray(json.loads((PREV/'evaluation.json').read_text())['hybrid']['rr'])
    for m,j in jobs.items():
        r=j.get();assert r['anchors']==anchors and r['vector_sha256']==hashes[m];(LOCAL/f'{m}_historical.json').write_text(json.dumps(r,indent=2))
        result={k:scores(r[k],gold,anchors) for k in ('native','hybrid')}
        result['historical_hybrid_vs_roberta12']=ci(np.asarray(result['hybrid']['rr'])-old,r0.clusters(panel))
        result['val_gate']=validation[m]['hybrid_vs_v1']['L95']>0
        result['distill_gate']=bool(result['val_gate'] and result['hybrid']['MRR10']>=.5);results[m]=result
        print('HISTORICAL',m,{k:result[k]['MRR10'] for k in ('native','hybrid')},'DISTILL_GATE',result['distill_gate'],flush=True)
    eligible=[m for m in models if results[m]['distill_gate']]
    selected=max(eligible,key=lambda m:(validation[m]['hybrid']['MRR10'],-models.index(m))) if eligible else None
    overall={'selection_sha256':X.sha(p),'results':results,'distill_selected':selected,'distill_gate':bool(eligible)}
    (LOCAL/'evaluation.json').write_text(json.dumps(overall,indent=2));print('DISTILL_SELECTED',selected,flush=True)
