"""Fit-only ridge probes of frozen Ising posterior and raw cue features."""
from collections import Counter
from pathlib import Path
import hashlib,json,sys,time,zipfile
import mlflow,numpy as np,sklearn
from scipy.special import expit,softmax
from sklearn.linear_model import Ridge
from mlflow.tracking import MlflowClient
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.audit_text8_canonical_evaluator import artifact_dir
from scripts.evaluate_semcor_grouped_baselines import ARCHIVE,VOCAB_RUN,collect,key
from scripts.evaluate_learnable_w_semcor import RUNS,q_unary,posterior
from word_energy.tracking import RunContract,log_contract,sha256_file,tracking_uri

def cue_features(examples,n):
    a=np.zeros((len(examples),n),dtype=np.float64)
    for i,x in enumerate(examples):
        for c in x['cues']:a[i,c]+=1/len(x['cues'])
    return a

def ridge_predict(train_x,train_y,test_x,standardize):
    if standardize:
        mu=train_x.mean(axis=0);sd=np.maximum(train_x.std(axis=0),1e-6)
        train_x=(train_x-mu)/sd;test_x=(test_x-mu)/sd
    model=Ridge(alpha=1.0,fit_intercept=True,solver='lsqr',tol=1e-10,max_iter=10000)
    model.fit(train_x,train_y);return (model.predict(test_x)>.5).astype(np.int8)

def main():
    start=time.monotonic();mlflow.set_tracking_uri(tracking_uri());client=MlflowClient()
    old=artifact_dir(client,'70f04e462a774756915b9fe0951c8686');prev=json.loads((old/'results.json').read_text());oldrows=json.loads((old/'paired_rows.json').read_text())
    base=json.loads((artifact_dir(client,'bd4c107ad9654a1288761a207dcd7d98')/'results.json').read_text())
    meta=json.loads((artifact_dir(client,VOCAB_RUN)/'config.json').read_text());words=meta['vocabulary']
    assert hashlib.sha256(json.dumps(words,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()==base['vocabulary_sha256']
    archive=ROOT/'data/semcor/semcor.zip';assert sha256_file(archive)==ARCHIVE
    vocab={w:i for i,w in enumerate(words)}
    with zipfile.ZipFile(archive) as z:
        names=[x for x in z.namelist() if '/tagfiles/' in x and x.endswith('.xml')];assert len(names)==352 and len({Path(x).name for x in names})==352
        outer=sorted(names,key=lambda n:key('semcor-fit-v1:',n))[:282];inner=sorted(outer,key=lambda n:key('semcor-inner-v1:',n))
        assert [key('semcor-inner-v1:',n) for n in inner[:225]]==base['inner_fit_document_hashes'] and [key('semcor-inner-v1:',n) for n in inner[225:]]==base['inner_validation_document_hashes']
        train=collect(z,inner[:225],vocab,set(words[:30]));val=collect(z,inner[225:],vocab,set(words[:30]))
    targets={};rows=[]
    for word,senses in sorted(train.items()):
        qual=[(s,x) for s,x in senses.items() if len(x)>=5 and len({a['doc'] for a in x})>=3]
        if len(qual)<2:continue
        chosen=dict(sorted(qual,key=lambda p:(-len(p[1]),p[0]))[:2]); labels=sorted(chosen)
        ev=[(s,x) for s in labels for x in val.get(word,{}).get(s,[])]
        if not ev:continue
        begin=len(rows)
        for s,x in ev:rows.append({'word':word,'sense':s,'doc':hashlib.sha256(('semcor-doc-v1:'+x['doc']).encode()).hexdigest(),'cue_count':len(x['cues'])})
        targets[word]={'labels':labels,'fit':[x for s in labels for x in chosen[s]],'fit_y':np.array([i for i,s in enumerate(labels) for x in chosen[s]]),'val':[x for _,x in ev],'idx':np.arange(begin,len(rows))}
    assert len(rows)==1279 and len(targets)==146
    assert all(all(r[k]==o[k] for k in ('word','sense','doc','cue_count')) for r,o in zip(rows,oldrows)) and len(rows)==len(oldrows)
    predictions={'cue_ridge':np.zeros(len(rows),np.int8)}
    for word,t in targets.items():
        predictions['cue_ridge'][t['idx']]=ridge_predict(cue_features(t['fit'],len(words)),t['fit_y'],cue_features(t['val'],len(words)),False)
    for seed,ids in RUNS.items():
        for arm,rid in zip(('fixed','learned'),ids):
            root=artifact_dir(client,rid);cfg=json.loads((root/'config.json').read_text());cp=root/'results/checkpoint.npz'
            assert client.get_run(rid).info.status=='FINISHED' and cfg['arm']==arm and cfg['seed']==seed and cfg['data_run']==VOCAB_RUN and sha256_file(cp)==cfg['checkpoint_sha256']
            with np.load(cp,allow_pickle=False) as z:p={k:z[k] for k in z.files}
            q=q_unary(p);r=softmax(p['interaction']);native=float(1.5*expit(p['strength']));cache={}
            for condition,lam in (('native',native),('zero',0.)):
                name=f'{seed}:{arm}:{condition}';predictions[name]=np.zeros(len(rows),np.int8)
                for word,t in targets.items():
                    fit=posterior(q,r,lam,vocab[word],t['fit'],cache);test=posterior(q,r,lam,vocab[word],t['val'],cache)
                    pred=ridge_predict(fit,t['fit_y'],test,True);predictions[name][t['idx']]=pred
                    if not lam:assert len(set(pred.tolist()))<=1
    truth=np.array([int(r['sense']==targets[r['word']]['labels'][1]) for r in rows]);correct={k:(p==truth).astype(np.int8) for k,p in predictions.items()}
    balanced_words=[w for w,t in targets.items() if len(set(truth[t['idx']]))==2];assert len(balanced_words)==94
    def metric(pred,idx=None):
        weights=np.bincount(np.arange(len(rows)) if idx is None else idx,minlength=len(rows));scores=[]
        for word in balanced_words:
            ix=targets[word]['idx'];rec=[]
            for label in (0,1):
                ii=ix[truth[ix]==label];total=weights[ii].sum()
                if not total:break
                rec.append(float(np.dot(weights[ii],pred[ii])/total))
            if len(rec)==2:scores.append(sum(rec)/2)
        return float(np.mean(scores)),len(scores)
    summary={k:{'balanced':metric(v)[0],'accuracy':float(v.mean()),'cue_count_accuracy':{str(n):float(v[[i for i,r in enumerate(rows) if r['cue_count']==n]].mean()) for n in (2,3,4)}} for k,v in correct.items()}
    docs=sorted({r['doc'] for r in rows});assert len(docs)==31
    bydoc={d:np.array([i for i,r in enumerate(rows) if r['doc']==d]) for d in docs};rng=np.random.default_rng(20261122)
    boots={f'{s}:{c}':[] for s in RUNS for c in ('zero','cue_ridge')};support=[]
    for _ in range(2000):
        idx=np.concatenate([bydoc[d] for d in rng.choice(docs,size=len(docs),replace=True)])
        for seed in RUNS:
            value,n=metric(correct[f'{seed}:learned:native'],idx)
            for label,control in [('zero',f'{seed}:learned:zero'),('cue_ridge','cue_ridge')]:boots[f'{seed}:{label}'].append(value-metric(correct[control],idx)[0])
        support.append(n)
    effects={k:{'point':summary[k.split(':')[0]+':learned:native']['balanced']-summary[(k.split(':')[0]+':learned:zero') if k.endswith(':zero') else 'cue_ridge']['balanced'],'interval':np.quantile(v,[.025,.975]).tolist()} for k,v in boots.items()}
    result={'source_run':'70f04e462a774756915b9fe0951c8686','sklearn_version':sklearn.__version__,'rows':len(rows),'targets':len(targets),'balanced_targets':len(balanced_words),'documents':len(docs),'summary':summary,'paired_effects':effects,'bootstrap_repetitions':2000,'bootstrap_target_support_min_max':[min(support),max(support)],'old_baseline':prev['context_nb_baseline'],'old_centroid':{k:v['target_macro_balanced'] for k,v in prev['summary'].items()},'elapsed_seconds':time.monotonic()-start,'limitations':'repeated dev; supervised per-target ridge; feature scales differ; 2 selected senses; no Gaussian, THRML or hardware'}
    mlflow.set_experiment('word-energy-learnable-w-strength')
    with mlflow.start_run(run_name='semcor-fit-only-linear-readout') as run:
        log_contract(mlflow,RunContract('classical','cpu_gpu_simulator','Ising6 posterior and raw-cue ridge probes','exact posterior, regularized linear readout','spins {-1,+1} and cue counts','beta=1','exact star, ridge LSQR',20261122,ARCHIVE,'225 fit / 57 inner validation; outer 70 unopened','up to 30 spins',result['limitations']),result)
        mlflow.log_dict(result,'results.json');mlflow.log_dict([dict(r,correct={k:int(v[i]) for k,v in correct.items()}) for i,r in enumerate(rows)],'paired_rows.json')
        for k,v in summary.items():mlflow.log_metric(k.replace(':','.')+'.balanced',v['balanced'])
        for p in (Path(__file__),ROOT/'notes/SEMCOR_LINEAR_READOUT_PROTOCOL.md',ROOT/'scripts/evaluate_learnable_w_semcor.py'):mlflow.log_artifact(str(p),'source_snapshot')
        print('RUN',run.info.run_id,json.dumps(result),flush=True)
if __name__=='__main__':main()
