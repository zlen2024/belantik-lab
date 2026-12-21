"""Train Qwen lexical rankings, then evaluate frozen student fields."""
import json,sys
from pathlib import Path
import modal
ROOT=Path(__file__).resolve().parents[1];LOCAL=ROOT/'experiments/w2e/qwen_distill_v1';BASE=Path('/results/qwen_distill_v1');LEX=ROOT/'experiments/w2e/wikilex_v1'
image=(modal.Image.from_id('im-XBsJotZ03hrX4GP5jLMTWO').env({'OPENBLAS_NUM_THREADS':'4','OMP_NUM_THREADS':'4','MKL_NUM_THREADS':'4'})
       .add_local_file(ROOT/'word_energy/__init__.py','/root/word_energy/__init__.py').add_local_dir(ROOT/'word_energy/w2e','/root/word_energy/w2e',ignore=['**/__pycache__/**']))
label_image=image.add_local_file(LEX/'wikilex_pairs.npz','/input/wikilex_pairs.npz')
volume=modal.Volume.from_name('word2energy-wt103-scale');app=modal.App('wordenergy-qwen-distill')
@app.function(image=label_image,gpu='L4',cpu=4,memory=16384,timeout=1800,retries=0,volumes={'/results':volume})
def train():
    from word_energy.w2e import qwen_distill as D
    volume.reload();return D.train(Path('/input/wikilex_pairs.npz'),Path('/results/x2static_teacher_v1/roberta/vectors.npz'),Path('/results/lexsub_teacher_v1/fit.json'),BASE,volume.commit)
@app.function(image=image,gpu='L4',cpu=4,memory=8192,timeout=900,retries=0,volumes={'/results':volume})
def rank(anchors):
    import jax,numpy as np,jax.numpy as jnp
    from word_energy.w2e import e1_direct as D,ising_ensemble as E
    volume.reload();meta=json.loads((BASE/'done.json').read_text());result={}
    for arm in ('static','selected'):
        path=BASE/f'{arm}.npz';key={'static':'static_sha','selected':'selected_sha','trained_final':'final_sha'}[arm]
        assert E.sha(path)==meta[key]
        with np.load(path,allow_pickle=False) as f:ids=f['ids'];h=jnp.asarray(f['fields'])
        find={int(w):i for i,w in enumerate(ids)}
        @jax.jit
        def score(i):return D.stable(h[i],h)
        rows=[]
        for a in anchors:
            i=find[a];s=np.asarray(score(i)).copy();s[i]=-np.inf;rows.append(ids[np.lexsort((ids,-s))[:10]].tolist())
        result[arm]=rows
    (BASE/'rankings.json').write_text(json.dumps(result));volume.commit();return result
@app.local_entrypoint()
def main(resume:bool=False):
    sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'));LOCAL.mkdir(parents=True,exist_ok=True)
    if not resume:
        j=train.spawn();print('TRAIN_CALL',j.object_id,flush=True);r=j.get();(LOCAL/'done.json').write_text(json.dumps(r,indent=2));print('TRAIN_READY',r['selected_epoch'],r['selected_validation']['MRR10'],flush=True)
    else:r=json.loads((LOCAL/'done.json').read_text())
    from word_energy.w2e import big,r0
    from w2e_eval_plan_a import ci
    import numpy as np
    _,idx,panel=big.load_panel();anchors=[idx[r['anchor']] for r in panel];j=rank.spawn(anchors);print('RANK_CALL',j.object_id,flush=True);rows=j.get();(LOCAL/'rankings.json').write_text(json.dumps(rows))
    def measure(ranks):
        rr=[]
        for r,p in zip(ranks,panel):
            gold={idx[w] for w in p['gold_in_vocab']};rank=next((k+1 for k,w in enumerate(r) if w in gold),None);rr.append(1/rank if rank else 0.)
        return {'MRR10':float(np.mean(rr)),'hits':int(np.count_nonzero(rr)),'rr':rr}
    scores={k:measure(v) for k,v in rows.items()};scores['selected_vs_static']=ci(np.asarray(scores['selected']['rr'])-np.asarray(scores['static']['rr']),r0.clusters(panel));(LOCAL/'evaluation.json').write_text(json.dumps(scores,indent=2));print('HISTORICAL',{k:(v.get('MRR10'),v.get('hits')) for k,v in scores.items()},flush=True)

